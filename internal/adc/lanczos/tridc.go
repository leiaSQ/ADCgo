package lanczos

// tridc.go — divide and conquer for the symmetric tridiagonal eigenproblem that carries only an
// eigenvector STRIP, with all of the strip's arithmetic expressed as dense products on a backend.
//
// WHY. tddiag (bandeig.go) is implicit QL: ~2 sweeps per eigenvalue, each a chain of plane rotations
// on adjacent columns of the strip. Every rotation shares a column with the next, so the chain is one
// dependency and no device can run it faster than a single core streams it — at the production shape
// (dim 308000, 3080 accumulated rows) that is ~1.5e15 flops at rotation speed, 11-13 h. Divide and
// conquer reaches the same eigenvectors as a product of a few dense factors, one per tree level, and
// applying a dense factor to the strip is a GEMM.
//
// WHY THE STRIP IS ENOUGH. With T = Q L Qᵀ the caller wants S·Q for a short, fat S (rows x n), never
// Q. Cuppen's merge writes Q = diag(Q1, Q2)·G·P·(U ⊕ I): the children's eigenvectors, the deflation
// rotations and permutation, and the eigenvectors U of a diagonal-plus-rank-one matrix. All of them
// act from the right, so S absorbs them column block by column block. The merge itself needs only
// two ROWS of each child's eigenvector matrix — the last row of Q1 and the first of Q2 form the
// rank-one vector — and those two rows are carried through the tree on the host at O(n) per column
// (dcState.first, dcState.last), the device the LAPACK singular-value code uses for the same reason
// (dlasda's VF/VL). No n x n object is ever formed: U is generated column batch by column batch from
// the secular roots and discarded once multiplied.
//
// NUMERICS. This follows LAPACK's dlaed0/dlaed2/dlaed3 line by line where it matters:
//
//   - the tear subtracts |e| from both neighbouring diagonals, so the rank-one weight rho is positive;
//   - deflation uses dlaed2's two tests and its tolerance, 8*eps*max(|d|max, |z|max);
//   - each secular root is found as an OFFSET from its nearest pole, so that every difference
//     d_i - lambda_j is known to high relative accuracy without forming lambda_j;
//   - the rank-one vector is then recomputed from the roots (Gu and Eisenstat), which is what makes
//     the computed U numerically orthogonal however the roots cluster.
//
// The root finder is the two-pole rational interpolation of dlaed4 ("the middle way") wrapped in a
// bracket: any step that leaves the bracket, or fails to halve the residual, is replaced by a
// bisection, so it terminates on every input instead of relying on the iteration's good behaviour.
//
// It is NOT bit-identical to tddiag — nothing about it could be — so it is opt-in. Eigenvalues agree
// to roundoff; strip columns agree up to sign, and up to a rotation inside any numerically degenerate
// cluster, which is the same freedom QL has.

import (
	"fmt"
	"math"
	"sort"
	"sync/atomic"

	"gonum.org/v1/gonum/lapack"
	lapackgonum "gonum.org/v1/gonum/lapack/gonum"

	"github.com/leiaSQ/ADCgo/internal/adc/parallel"
	"github.com/leiaSQ/goHPC/backend"
)

const (
	// dcLeafDefault is the largest subproblem solved directly by dense QL on the host. Below it the
	// merges are thousands of tiny device products whose launch latency exceeds their arithmetic; at
	// 512 a leaf is 6*512^3 = 8e8 scalar flops, the leaves of a production solve (~600 of them) run
	// concurrently, and their eigenvector matrices total ~1.3 GB.
	dcLeafDefault = 512

	// dcBatchElems bounds one uploaded batch of secular eigenvectors: 2^27 float64 = 1 GiB. The batch
	// is k rows by however many columns fit, so it only shapes the launches, not the result.
	dcBatchElems = 1 << 27

	// dcEps is LAPACK's dlamch('E'), the relative machine precision 2^-53.
	dcEps = 1.1102230246251565e-16

	// dcSecularMaxIter caps one root's iterations. The bracket guarantees termination long before it;
	// the cap only bounds the cost of a pathological case.
	dcSecularMaxIter = 400

	// dcParallelMin is the least scalar work worth spreading over goroutines.
	dcParallelMin = 1 << 16
)

// devStrip is a rows x n column-major panel resident on a backend with a tight leading dimension
// (column j at j*rows), plus a scratch panel of the same shape and one scratch column.
//
// Everything the reduction stages do to the eigenvector strip goes through it, so a stage written
// against it runs unchanged on the host backend (which is what the tests use) and on a device.
type devStrip struct {
	be       backend.Backend
	cur, alt backend.Vector
	tmp      backend.Vector
	rows, n  int
}

// newDevStrip uploads the rows x n column-major host panel z, whose columns are ld apart.
func newDevStrip(be backend.Backend, z []float64, rows, ld, n int) *devStrip {
	s := &devStrip{be: be, rows: rows, n: n}
	if rows == 0 || n == 0 {
		return s
	}
	// Always through a private tight copy: a host backend's Upload may alias its argument, and the
	// caller keeps z as the fallback if the solve reports failure.
	tight := make([]float64, rows*n)
	parallel.Chunks(n, parallel.ChunkWorkers(n), func(_, lo, hi int) {
		for j := lo; j < hi; j++ {
			copy(tight[j*rows:(j+1)*rows], z[j*ld:j*ld+rows])
		}
	})
	s.cur = be.Upload(tight)
	return s
}

// scratch allocates the scratch panel and column on first use. The band reduction never needs
// them, and at the production shape the panel is several GB of device memory.
func (s *devStrip) scratch() {
	if s.live() && s.alt == nil {
		s.alt = s.be.Alloc(s.rows * s.n)
		s.tmp = s.be.Alloc(s.rows)
	}
}

// live reports whether there is any strip to transform; an eigenvalue-only solve has none.
func (s *devStrip) live() bool { return s.rows > 0 && s.n > 0 }

// cols views columns [c0, c0+k) of panel v.
func (s *devStrip) cols(v backend.Vector, c0, k int) backend.BlockView {
	return backend.BlockView{V: v.Slice(c0*s.rows, k*s.rows), Rows: s.rows, Cols: k, Ld: s.rows}
}

// mul sets dst[:, dc:dc+k] = src[:, sc:sc+m] * u for the m x k column-major host matrix u.
func (s *devStrip) mul(dst backend.Vector, dc int, src backend.Vector, sc, m int, u []float64, k int) {
	if !s.live() || m == 0 || k == 0 {
		return
	}
	ud := s.be.Upload(u[:m*k])
	s.be.Gemm(false, false, 1, s.cols(src, sc, m),
		backend.BlockView{V: ud, Rows: m, Cols: k, Ld: m}, 0, s.cols(dst, dc, k))
	s.be.Free(ud)
}

// copyCols copies k columns from src at sc to dst at dc.
func (s *devStrip) copyCols(dst backend.Vector, dc int, src backend.Vector, sc, k int) {
	if !s.live() || k == 0 {
		return
	}
	// In pieces: a device BLAS counts elements in a 32-bit int, and a production strip is within
	// a factor of two of that.
	step := max(1, devChunkElems/s.rows)
	for o := 0; o < k; o += step {
		m := min(step, k-o)
		s.be.Copy(dst.Slice((dc+o)*s.rows, m*s.rows), src.Slice((sc+o)*s.rows, m*s.rows))
	}
}

// devChunkElems is the most elements handed to one level-1 device call.
const devChunkElems = 1 << 28

// devNrm2 is the 2-norm of a resident vector of any length, accumulated over pieces a 32-bit
// element count can address.
func devNrm2(be backend.Backend, v backend.Vector) float64 {
	n, ss := v.Len(), 0.0
	for o := 0; o < n; o += devChunkElems {
		x := be.Nrm2(v.Slice(o, min(devChunkElems, n-o)))
		ss += x * x
	}
	return math.Sqrt(ss)
}

// rot applies LAPACK's drot to columns i and j of the current panel: x <- c*x + sn*y,
// y <- c*y - sn*x.
func (s *devStrip) rot(i, j int, c, sn float64) {
	if !s.live() {
		return
	}
	x, y := s.cur.Slice(i*s.rows, s.rows), s.cur.Slice(j*s.rows, s.rows)
	s.be.Copy(s.tmp, x)
	s.be.Scal(c, x)
	s.be.Axpy(sn, y, x)
	s.be.Scal(c, y)
	s.be.Axpy(-sn, s.tmp, y)
}

// download returns the current panel as a tight rows x n column-major host slice.
func (s *devStrip) download() []float64 {
	if !s.live() {
		return nil
	}
	return s.be.Download(s.cur)
}

// free releases the backend storage.
func (s *devStrip) free() {
	if !s.live() {
		return
	}
	s.be.Free(s.cur)
	if s.alt != nil {
		s.be.Free(s.alt)
		s.be.Free(s.tmp)
	}
	s.cur, s.alt, s.tmp = nil, nil, nil
}

// dcNode is one subproblem [lo,hi) of the tree; mid is the tear, or -1 for a leaf.
type dcNode struct{ lo, hi, mid int }

// dcState is the host side of one divide-and-conquer solve. vals, first and last are indexed by
// strip COLUMN: after a node is solved, vals[lo:hi] are its eigenvalues in the order its columns
// hold them (not sorted), and first/last are the first and last rows of its eigenvector matrix in
// that same order.
type dcState struct {
	n                 int
	e                 []float64 // e[i] couples i and i+1
	vals, first, last []float64
	s                 *devStrip
	bad               atomic.Bool
}

// tridiagStripDC diagonalizes the symmetric tridiagonal with diagonal d and off-diagonal e (e[i]
// couples i and i+1; len(e) >= len(d)-1) and right-multiplies the strip by its eigenvector matrix.
//
// It returns the eigenvalues in COLUMN order — vals[c] belongs to strip column c — which is not
// sorted: a node's output is laid out as its secular roots followed by its deflated eigenvalues,
// and sorting would be a pass over the whole strip per tree level for an order nothing here needs.
// The caller sorts once, when it brings the strip home.
//
// ok is false when a leaf's QL failed to converge or a secular eigenvector came out non-finite. d
// and e are not modified, so the caller can fall back to tddiag; the strip, however, is then in an
// undefined state and must be rebuilt from its source.
func tridiagStripDC(d, e []float64, s *devStrip, leaf int) (vals []float64, ok bool) {
	n := len(d)
	if n == 0 {
		return nil, true
	}
	if leaf <= 0 {
		leaf = dcLeafDefault
	}
	s.scratch()
	dc := &dcState{n: n, e: e, s: s,
		vals: append([]float64(nil), d...), first: make([]float64, n), last: make([]float64, n)}

	var leaves, merges []dcNode
	var build func(lo, hi int)
	build = func(lo, hi int) {
		if hi-lo <= leaf {
			leaves = append(leaves, dcNode{lo, hi, -1})
			return
		}
		mid := lo + (hi-lo)/2
		build(lo, mid)
		build(mid, hi)
		merges = append(merges, dcNode{lo, hi, mid}) // post-order: children before parents
	}
	build(0, n)

	// The tears, all of them up front (dlaed0): removing |e| from both neighbours of a cut leaves a
	// rank-one coupling of positive weight.
	for _, m := range merges {
		r := math.Abs(e[m.mid-1])
		dc.vals[m.mid-1] -= r
		dc.vals[m.mid] -= r
	}

	// Leaves: dense QL on the host, concurrently, and ALL of them before the strip is touched so
	// that a non-converged leaf is reported while the caller's data is still intact.
	qs := make([][]float64, len(leaves))
	parallel.HeavyRows(len(leaves), func(li int) {
		lf := leaves[li]
		m := lf.hi - lf.lo
		if m == 1 {
			dc.first[lf.lo], dc.last[lf.lo] = 1, 1
			return
		}
		dl := dc.vals[lf.lo:lf.hi]
		el := make([]float64, m)
		copy(el, e[lf.lo:lf.hi-1])
		zq := make([]float64, m*m)
		work := make([]float64, max(1, 2*m-2))
		if !(lapackgonum.Implementation{}).Dsteqr(lapack.EVTridiag, m, dl, el, zq, m, work) {
			dc.bad.Store(true)
			return
		}
		// gonum's z is row-major; the strip product wants it column-major.
		u := make([]float64, m*m)
		for i := range m {
			row := zq[i*m : (i+1)*m]
			for j, v := range row {
				u[j*m+i] = v
			}
		}
		copy(dc.first[lf.lo:lf.hi], zq[:m])
		copy(dc.last[lf.lo:lf.hi], zq[(m-1)*m:])
		qs[li] = u
	})
	if dc.bad.Load() {
		return nil, false
	}
	for li, lf := range leaves {
		if m := lf.hi - lf.lo; qs[li] != nil {
			s.mul(s.alt, lf.lo, s.cur, lf.lo, m, qs[li], m)
			s.copyCols(s.cur, lf.lo, s.alt, lf.lo, m)
			qs[li] = nil
		}
	}

	for _, m := range merges {
		dc.merge(m)
		if dc.bad.Load() {
			return nil, false
		}
	}
	return dc.vals, true
}

// merge combines the two solved children of nd into the eigen-decomposition of nd.
func (dc *dcState) merge(nd dcNode) {
	lo, mid, hi := nd.lo, nd.mid, nd.hi
	nn, n1 := hi-lo, mid-lo
	root := nn == dc.n
	D, F, L := dc.vals[lo:hi], dc.first[lo:hi], dc.last[lo:hi]

	// The rank-one vector is the last row of Q1 above the first row of Q2, the latter carrying the
	// sign of the torn element; scaled to unit length, which doubles rho (dlaed1/dlaed2).
	rho0 := dc.e[mid-1]
	sgn := 1.0
	if rho0 < 0 {
		sgn = -1
	}
	z := make([]float64, nn)
	for i := 0; i < n1; i++ {
		z[i] = L[i] * math.Sqrt2 / 2
	}
	for i := n1; i < nn; i++ {
		z[i] = sgn * F[i] * math.Sqrt2 / 2
	}
	// The node's own boundary rows before the merge transform: diag(Q1,Q2)'s first row is Q1's
	// padded with zeros, its last row Q2's.
	for i := n1; i < nn; i++ {
		F[i] = 0
	}
	for i := 0; i < n1; i++ {
		L[i] = 0
	}
	rho := 2 * math.Abs(rho0)
	if rho == 0 {
		return // the halves are decoupled; their eigenpairs are the node's
	}

	// Deflation, dlaed2.
	dmax, zmax := 0.0, 0.0
	for i := range D {
		dmax = math.Max(dmax, math.Abs(D[i]))
		zmax = math.Max(zmax, math.Abs(z[i]))
	}
	tol := 8 * dcEps * math.Max(dmax, zmax)
	if rho*zmax <= tol {
		return
	}
	idx := make([]int, nn)
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return D[idx[a]] < D[idx[b]] })
	live := make([]int, 0, nn) // the poles of the secular problem, ascending
	defl := make([]int, 0, nn)
	pj := -1
	for _, nj := range idx {
		if rho*math.Abs(z[nj]) <= tol {
			defl = append(defl, nj) // negligible weight: d[nj] is already an eigenvalue
			continue
		}
		if pj < 0 {
			pj = nj
			continue
		}
		sv, cv := z[pj], z[nj]
		tau := math.Hypot(cv, sv)
		t := D[nj] - D[pj]
		cv /= tau
		sv = -sv / tau
		if math.Abs(t*cv*sv) <= tol {
			// Two poles too close to separate: rotate their columns so that all of the weight sits on
			// nj, which deflates pj.
			z[nj], z[pj] = tau, 0
			F[pj], F[nj] = cv*F[pj]+sv*F[nj], cv*F[nj]-sv*F[pj]
			L[pj], L[nj] = cv*L[pj]+sv*L[nj], cv*L[nj]-sv*L[pj]
			dc.s.rot(lo+pj, lo+nj, cv, sv)
			dp := D[pj]*cv*cv + D[nj]*sv*sv
			D[nj] = D[pj]*sv*sv + D[nj]*cv*cv
			D[pj] = dp
			defl = append(defl, pj)
		} else {
			live = append(live, pj)
		}
		pj = nj
	}
	if pj >= 0 {
		live = append(live, pj)
	}
	k := len(live)
	if k == 0 {
		return
	}

	dk, zk, z2 := make([]float64, k), make([]float64, k), make([]float64, k)
	for p, i := range live {
		dk[p], zk[p], z2[p] = D[i], z[i], z[i]*z[i]
	}

	// The secular roots, each as an offset tau from its origin pole.
	orig := make([]int32, k)
	tau := make([]float64, k)
	parallel.Chunks(k, dcWorkers(k, k), func(_, a, b int) {
		delta := make([]float64, k)
		for j := a; j < b; j++ {
			o, t := secularRoot(dk, z2, rho, j, delta)
			orig[j], tau[j] = int32(o), t
		}
	})

	// Gu-Eisenstat: the rank-one vector for which the computed roots are EXACT,
	//
	//	zh_i^2 = prod_j (lambda_j - d_i) / prod_{j != i} (d_j - d_i)      (up to the factor 1/rho),
	//
	// accumulated as a product of ratios with the exponent carried separately, since k of them can
	// leave the float64 range long before the product does.
	zh := make([]float64, k)
	parallel.Chunks(k, dcWorkers(k, k), func(_, a, b int) {
		for i := a; i < b; i++ {
			di := dk[i]
			m, ex := 1.0, 0
			for j := 0; j < k; j++ {
				num := (di - dk[orig[j]]) - tau[j]
				if j == i {
					m *= num
				} else {
					m *= num / (di - dk[j])
				}
				if am := math.Abs(m); am < 1e-150 || am > 1e150 {
					f, x := math.Frexp(m)
					m, ex = f, ex+x
				}
			}
			f, x := math.Frexp(math.Abs(m))
			ex += x
			if ex%2 != 0 {
				f, ex = 2*f, ex-1
			}
			zh[i] = math.Copysign(math.Ldexp(math.Sqrt(f), ex/2), zk[i])
		}
	})

	// Gather the columns into the order the merge writes them back in: the secular poles first,
	// ascending, then the deflated ones. Contiguous runs move in one copy.
	order := append(append(make([]int, 0, nn), live...), defl...)
	for p := 0; p < nn; {
		q := p + 1
		for q < nn && order[q] == order[q-1]+1 {
			q++
		}
		dc.s.copyCols(dc.s.alt, lo+p, dc.s.cur, lo+order[p], q-p)
		p = q
	}
	var fg, lg, fn, ln []float64
	if !root {
		fg, lg = make([]float64, k), make([]float64, k)
		for p, i := range live {
			fg[p], lg[p] = F[i], L[i]
		}
		fn, ln = make([]float64, k), make([]float64, k)
	}

	// U = [ zh_i / (d_i - lambda_j) ] with unit columns, generated and multiplied a batch of
	// columns at a time.
	cb := max(1, min(k, dcBatchElems/k))
	u := make([]float64, k*cb)
	for j0 := 0; j0 < k; j0 += cb {
		c := min(cb, k-j0)
		parallel.Chunks(c, dcWorkers(c, k), func(_, a, b int) {
			for jj := a; jj < b; jj++ {
				j := j0 + jj
				col := u[jj*k : (jj+1)*k]
				dj, tj := dk[orig[j]], tau[j]
				ss := 0.0
				for i := range col {
					v := zh[i] / ((dk[i] - dj) - tj)
					col[i] = v
					ss += v * v
				}
				if !(ss > 0) || math.IsInf(ss, 0) {
					dc.bad.Store(true)
					return
				}
				inv := 1 / math.Sqrt(ss)
				for i := range col {
					col[i] *= inv
				}
				if !root {
					sf, sl := 0.0, 0.0
					for i, v := range col {
						sf += fg[i] * v
						sl += lg[i] * v
					}
					fn[j], ln[j] = sf, sl
				}
			}
		})
		if dc.bad.Load() {
			return
		}
		dc.s.mul(dc.s.cur, lo+j0, dc.s.alt, lo, k, u, c)
	}
	dc.s.copyCols(dc.s.cur, lo+k, dc.s.alt, lo+k, nn-k)

	// The node's eigenvalues and boundary rows, in the new column order.
	nd2 := make([]float64, nn)
	for j := 0; j < k; j++ {
		nd2[j] = dk[orig[j]] + tau[j]
	}
	for q, i := range defl {
		nd2[k+q] = D[i]
	}
	if !root {
		nf, nl := make([]float64, nn), make([]float64, nn)
		copy(nf, fn)
		copy(nl, ln)
		for q, i := range defl {
			nf[k+q], nl[k+q] = F[i], L[i]
		}
		copy(F, nf)
		copy(L, nl)
	}
	copy(D, nd2)
}

// dcWorkers is how many goroutines a loop of `items` iterations costing `per` scalar operations
// each should use: one when the whole loop is too small to repay a spawn.
func dcWorkers(items, per int) int {
	if items*per < dcParallelMin {
		return 1
	}
	return parallel.ChunkWorkers(items)
}

// secularRoot finds the j-th root of the secular equation
//
//	f(lambda) = 1 + rho * sum_i z2[i] / (d[i] - lambda) = 0,     rho > 0, d strictly ascending, z2 > 0,
//
// which lies in (d[j], d[j+1]) for j < k-1 and in (d[k-1], d[k-1] + rho*sum z2] for the last. It
// returns the index of the pole nearest the root and the root's offset tau from it, so that
// lambda = d[orig] + tau. Working in tau rather than lambda is the point: the caller needs
// d[i] - lambda to high RELATIVE accuracy for every i, and (d[i] - d[orig]) - tau has it where
// d[i] - lambda would have cancelled.
//
// delta is scratch of length len(d).
func secularRoot(d, z2 []float64, rho float64, j int, delta []float64) (orig int, tau float64) {
	k := len(d)
	if k == 1 {
		return 0, rho * z2[0]
	}
	// The sum is split between the poles at and below `split` (psi) and those above (phi), each
	// accumulated from its far end inward so the small terms are added first. dpsi and dphi are the
	// derivatives, both positive: f increases monotonically between consecutive poles.
	var split int
	sums := func(t float64) (psi, dpsi, phi, dphi float64) {
		for i := 0; i <= split; i++ {
			den := delta[i] - t
			q := z2[i] / den
			psi += q
			dpsi += q / den
		}
		for i := k - 1; i > split; i-- {
			den := delta[i] - t
			q := z2[i] / den
			phi += q
			dphi += q / den
		}
		return
	}

	// The bracket [lo, hi] holds the root and never contains a pole, so lo and hi share a sign.
	var lo, hi float64
	if j < k-1 {
		split = j
		gap := d[j+1] - d[j]
		for i := range delta {
			delta[i] = d[i] - d[j]
		}
		tau = gap / 2
		psi, _, phi, _ := sums(tau)
		if 1+rho*(psi+phi) >= 0 {
			// Root in the lower half: origin d[j]. Since phi only grows toward d[j+1],
			// f(t) <= 1 + rho*phi(mid) - rho*z2[j]/t on (0, mid], which bounds the root away from 0.
			orig = j
			lo, hi = math.Min(rho*z2[j]/(1+rho*phi), tau), tau
		} else {
			// Root in the upper half: origin d[j+1], and the mirror-image bound from psi.
			orig = j + 1
			for i := range delta {
				delta[i] = d[i] - d[j+1]
			}
			tau = -gap / 2
			lo, hi = tau, math.Max(rho*z2[j+1]/(1+rho*psi), tau)
			if !(hi < 0) {
				hi = -math.SmallestNonzeroFloat64
			}
		}
	} else {
		// Last root: every pole is to its left. The interpolation uses the two nearest, k-2 and
		// k-1, so the split sits between them and "phi" is the single term of the last pole.
		split = k - 2
		orig = k - 1
		for i := range delta {
			delta[i] = d[i] - d[k-1]
		}
		sum := 0.0
		for _, v := range z2 {
			sum += v
		}
		lo, hi = rho*z2[k-1], rho*sum
		tau = lo + (hi-lo)/2
	}

	bisect := func() float64 {
		switch {
		case lo > 0 && hi > 4*lo:
			return math.Sqrt(lo) * math.Sqrt(hi)
		case hi < 0 && lo < 4*hi:
			return -math.Sqrt(-lo) * math.Sqrt(-hi)
		}
		return lo + (hi-lo)/2
	}
	fprev := math.Inf(1)
	force := false
	for it := 0; it < dcSecularMaxIter; it++ {
		psi, dpsi, phi, dphi := sums(tau)
		f := 1 + rho*(psi+phi)
		df := rho * (dpsi + dphi)
		if f == 0 || math.IsNaN(f) {
			break
		}
		if f < 0 {
			lo = tau
		} else {
			hi = tau
		}
		// dlaed4's stopping rule: the residual is below the rounding error of its own evaluation.
		if math.Abs(f) <= dcEps*(8*(1+rho*(math.Abs(psi)+math.Abs(phi)))+math.Abs(tau)*df) {
			break
		}
		if hi-lo <= 2*dcEps*math.Max(math.Abs(lo), math.Abs(hi)) {
			break
		}
		// A step that did not at least halve the residual is followed by a bisection, which is what
		// bounds the iteration count regardless of how the interpolation behaves.
		slow := math.Abs(f) > fprev/2
		fprev = math.Abs(f)
		if force || slow {
			tau, force = bisect(), false
			continue
		}

		// The middle way: model psi by s + p/(dL - x) and phi by S + P/(dR - x), matching value and
		// slope at tau, and solve the resulting quadratic c*eta^2 - A*eta + B = 0 for the step.
		dL, dR := delta[split]-tau, delta[split+1]-tau
		c := f - rho*dpsi*dL - rho*dphi*dR
		A := c*(dL+dR) + rho*(dpsi*dL*dL+dphi*dR*dR)
		B := dL * dR * f
		disc := A*A - 4*c*B
		if disc < 0 {
			disc = 0
		}
		q := (A + math.Copysign(math.Sqrt(disc), A)) / 2
		next, found := 0.0, false
		try := func(eta float64) {
			if x := tau + eta; !found && !math.IsNaN(x) && x > lo && x < hi {
				next, found = x, true
			}
		}
		if q != 0 {
			try(B / q)
		}
		if c != 0 {
			try(q / c)
		}
		if df > 0 {
			try(-f / df)
		}
		if !found {
			next = bisect()
			force = false
		}
		tau = next
	}
	return orig, tau
}

// tridiagDC is tddiag's replacement on the GEMM route: it diagonalizes the tridiagonal bnd2td left
// in (d, e) — e[i] coupling i-1 and i, as bnd2td stores it — and leaves the ascending eigenvalues in
// d and the correspondingly ordered strip in za.z, exactly the state tddiag's sort ends in.
//
// It returns false, with d, e and za.z as it found them, when the divide and conquer reports a
// failure; the caller then runs tddiag instead. That is why the strip is worked on as a private
// upload rather than in place.
func tridiagDC(be backend.Backend, za *zAccum, n int, d, e []float64) bool {
	// Everything the reduction deferred has to land before the strip is read, and a device replay's
	// copy has to come home: from here on the strip lives on `be`, which need not be that device.
	za.flush()
	if za.dev != nil {
		za.dev.Download(za.z)
		za.dev.Free()
		za.dev = nil
	}
	if n == 1 {
		return true
	}
	if c := firstNonFiniteStrip(za.z, za.rows, za.ld, n); c >= 0 {
		panic(fmt.Sprintf("lanczos: banded eigensolve: the band->tridiagonal chase left a "+
			"non-finite eigenvector row in column %d of %d", c, n))
	}
	s := newDevStrip(be, za.z, za.rows, za.ld, n)
	defer s.free()
	vals, ok := tridiagStripDC(d, e[1:n], s, 0)
	if !ok {
		return false
	}
	// One sort, on the host, folded into the copy home. Stable, so equal eigenvalues keep their
	// column order and the result does not depend on the sort's internals.
	perm := make([]int, n)
	for i := range perm {
		perm[i] = i
	}
	sort.SliceStable(perm, func(a, b int) bool { return vals[perm[a]] < vals[perm[b]] })
	tight := s.download()
	parallel.Chunks(n, parallel.ChunkWorkers(n), func(_, lo, hi int) {
		for c := lo; c < hi; c++ {
			d[c] = vals[perm[c]]
			if za.rows > 0 {
				copy(za.z[c*za.ld:c*za.ld+za.rows], tight[perm[c]*za.rows:(perm[c]+1)*za.rows])
			}
		}
	})
	return true
}
