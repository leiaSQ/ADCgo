package lanczos

// sbrdev.go — stage 1 of the GEMM route: narrow a symmetric band matrix from half-bandwidth bw to b2
// in ONE sweep of successive band reduction, with the matrix and the eigenvector strip resident on a
// backend and every update a dense product there.
//
// WHY ANOTHER STAGE 1. sbr.go reduces by explicit square QR factors and can at most halve the
// bandwidth per sweep, so 3079 -> 128 is five sweeps, each paying the full strip term 4*rows*n^2 and
// each QR and product running on the host; at the production shape that stage is ~33 h. Here a panel
// is nb columns wide whatever the amount of narrowing, its reflectors are kept in compact WY form
// (Q = I - V T Vᵀ, V with nb columns), and a single sweep reaches any b2 >= nb. One sweep costs
//
//	strip   4 * rows * n^2          (once, not once per halving)
//	band    24 * bw * n^2           (both triangles are stored, see below)
//
// flops, all of it GEMM with one operand nb wide — a device's work, not a core's.
//
// THE SWEEP. With d = bw - b2 sub-diagonals to remove and h = d + nb:
//
//	for block column [j, j+nb):
//	    window rows [j+b2, j+b2+h); QR of the h x nb panel in the block's columns
//	    similarity by that Q on the window                      <- "first" window
//	    then down the band, stride bw:
//	        window rows [w, w+h), w = previous w + bw
//	        QR of the h x nb panel in the FIRST nb columns of the previous window
//	        similarity by that Q                                 <- "chase" window
//
// The first QR leaves a triangle whose diagonal is b2 below the main one, which is the new
// bandwidth. Its column side spills a bulge below the old band; a chase window removes that bulge
// from nb columns only. The rest of the bulge is deliberately LEFT: the next block column's window
// at the same depth starts nb further down and re-mixes exactly those columns, so the leftover is
// absorbed there rather than chased at full width, and the fill never grows beyond
// bw + h - 1 off the diagonal. That bound, the window geometry, and the two column ranges a
// window's rows actually reach (b2 to the left of a first window, bw to the left of a chase window,
// bw below either) are not derived here — they are asserted on a dense matrix by
// TestSBRDeviceGeometry, which is the only reason to trust them.
//
// nb <= b2 is required: the panel columns of block column j+nb must already be clean when it is
// reached, and they are the columns the previous chase cleaned only if the block does not outrun
// the new band.
//
// STORAGE. Both triangles, as a column-major band of half-width L = bw + h - 1: element (r, c) at
// c*(2L+1) + r - c + L. Seen with leading dimension 2L instead of 2L+1 that is an ordinary dense
// column-major matrix — (r, c) at c*2L + r + L — so any rectangular block lying inside the band is
// a plain panel view, and a window's row update and column update are each one GEMM pair on such a
// view. Storing the upper triangle as well doubles the band arithmetic; the alternative is a
// symmetric rank-2k update and a symmetric product, which the backend does not have.

import (
	"fmt"
	"math"
	"time"

	"github.com/leiaSQ/ADCgo/internal/adc/parallel"
	"github.com/leiaSQ/goHPC/backend"
)

// sbrDevUploadElems bounds one chunk of the band upload: 2^26 float64 = 512 MiB of host staging.
const sbrDevUploadElems = 1 << 26

// sbrDevBand is the full (two-triangle) band matrix resident on a backend.
type sbrDevBand struct {
	be   backend.Backend
	v    backend.Vector
	n, l int // dimension and stored half-width
}

// block views rows [r0, r0+m) x cols [c0, c0+k) as a dense panel. The whole rectangle must lie
// within the stored band; anything else would alias a neighbouring column's storage, so it panics.
func (b *sbrDevBand) block(r0, m, c0, k int) backend.BlockView {
	if m <= 0 || k <= 0 || r0 < 0 || c0 < 0 || r0+m > b.n || c0+k > b.n ||
		r0+m-1-c0 > b.l || c0+k-1-r0 > b.l {
		panic(fmt.Sprintf("lanczos: band block rows [%d,%d) x cols [%d,%d) leaves the stored "+
			"half-width %d (n=%d)", r0, r0+m, c0, c0+k, b.l, b.n))
	}
	ld := 2 * b.l
	return backend.BlockView{V: b.v.Slice(c0*ld+r0+b.l, (k-1)*ld+m), Rows: m, Cols: k, Ld: ld}
}

// uploadBandFull puts the lower-stored band matrix bs on the backend with both triangles and
// half-width l, a chunk of columns at a time so the host never holds the widened matrix.
func uploadBandFull(be backend.Backend, bs bandStorage, l int) *sbrDevBand {
	n, bw, ldb := bs.dim, bs.band, 2*l+1
	b := &sbrDevBand{be: be, v: be.Alloc(n * ldb), n: n, l: l}
	chunk := max(1, sbrDevUploadElems/ldb)
	buf := make([]float64, min(chunk, n)*ldb)
	for c0 := 0; c0 < n; c0 += chunk {
		k := min(chunk, n-c0)
		clear(buf[:k*ldb])
		for c := c0; c < c0+k; c++ {
			col := buf[(c-c0)*ldb : (c-c0+1)*ldb]
			for i := 0; i <= bw && c+i < n; i++ {
				col[l+i] = bs.at(c, i) // element (c+i, c)
			}
			for i := 1; i <= bw && c-i >= 0; i++ {
				col[l-i] = bs.at(c-i, i) // element (c-i, c), by symmetry
			}
		}
		up := be.Upload(buf[:k*ldb])
		be.Copy(b.v.Slice(c0*ldb, k*ldb), up)
		be.Free(up)
	}
	return b
}

// downloadLower returns the diagonal and the first b2 sub-diagonals as a bandStorage.
func (b *sbrDevBand) downloadLower(b2 int) bandStorage {
	out := newBandStorage(b.n, b2)
	ldb := 2*b.l + 1
	if sd, ok := b.be.(backend.StridedDownloader); ok {
		// Column c's lower entries start l into its storage and the columns are ldb apart: one
		// strided transfer, already in bandStorage's layout.
		copy(out.data, sd.Download2D(b.v.Slice(b.l, (b.n-1)*ldb+b2+1), b2+1, b.n, ldb))
		return out
	}
	for c := 0; c < b.n; c++ {
		copy(out.data[c*(b2+1):(c+1)*(b2+1)], b.be.Download(b.v.Slice(c*ldb+b.l, b2+1)))
	}
	return out
}

// downloadBlock returns a block as an m x k column-major host slice.
func downloadBlock(be backend.Backend, v backend.BlockView) []float64 {
	if sd, ok := be.(backend.StridedDownloader); ok {
		return sd.Download2D(v.V, v.Rows, v.Cols, v.Ld)
	}
	out := make([]float64, v.Rows*v.Cols)
	for c := range v.Cols {
		copy(out[c*v.Rows:(c+1)*v.Rows], be.Download(v.Col(c)))
	}
	return out
}

// houseQR factorizes the m x n column-major matrix a (leading dimension m) by Householder
// reflections and returns them in compact WY form: Q = I - V*T*Vᵀ with V m x k unit lower
// trapezoidal and T k x k upper triangular, both column-major, such that QᵀA is upper triangular.
// k = min(m-1, n) is the number of reflectors; a is overwritten. LAPACK's dgeqr2 followed by dlarft.
func houseQR(a []float64, m, n int) (v, t []float64, k int) {
	k = min(m-1, n)
	if k <= 0 {
		return nil, nil, 0
	}
	tau := make([]float64, k)
	for c := 0; c < k; c++ {
		col := a[c*m : (c+1)*m]
		alpha := col[c]
		// The norm of the part to annihilate, scaled so that neither a huge nor a tiny column
		// squares out of range.
		scale, ssq := 0.0, 1.0
		for _, x := range col[c+1:] {
			if x != 0 {
				if ax := math.Abs(x); scale < ax {
					ssq = 1 + ssq*(scale/ax)*(scale/ax)
					scale = ax
				} else {
					ssq += (ax / scale) * (ax / scale)
				}
			}
		}
		xnorm := scale * math.Sqrt(ssq)
		if xnorm == 0 {
			continue // already zero below the diagonal: this reflector is the identity
		}
		beta := -math.Copysign(math.Hypot(alpha, xnorm), alpha)
		tau[c] = (beta - alpha) / beta
		inv := 1 / (alpha - beta)
		for i := c + 1; i < m; i++ {
			col[i] *= inv
		}
		col[c] = beta
		for cc := c + 1; cc < n; cc++ {
			o := a[cc*m : (cc+1)*m]
			s := o[c]
			for i := c + 1; i < m; i++ {
				s += col[i] * o[i]
			}
			s *= tau[c]
			o[c] -= s
			for i := c + 1; i < m; i++ {
				o[i] -= s * col[i]
			}
		}
	}
	v = make([]float64, m*k)
	for c := 0; c < k; c++ {
		v[c*m+c] = 1
		copy(v[c*m+c+1:(c+1)*m], a[c*m+c+1:(c+1)*m])
	}
	t = make([]float64, k*k)
	for i := 0; i < k; i++ {
		if tau[i] == 0 {
			continue
		}
		vi := v[i*m : (i+1)*m]
		for p := 0; p < i; p++ {
			vp := v[p*m : (p+1)*m]
			s := 0.0
			for r := i; r < m; r++ {
				s += vp[r] * vi[r]
			}
			t[i*k+p] = -tau[i] * s
		}
		for p := 0; p < i; p++ {
			s := 0.0
			for q := p; q < i; q++ {
				s += t[q*k+p] * t[i*k+q]
			}
			t[i*k+p] = s
		}
		t[i*k+i] = tau[i]
	}
	return v, t, k
}

// sbrDevice narrows bs from its half-bandwidth to b2 in one sweep with panels nb wide, on backend
// be, right-multiplying the strip s by the same orthogonal transform. It returns the narrowed
// matrix. progress, when non-nil, is called with the block column reached.
func sbrDevice(be backend.Backend, bs bandStorage, b2, nb int, s *devStrip,
	progress func(done, total int, elapsed time.Duration)) bandStorage {
	n, bw := bs.dim, bs.band
	if b2 < 1 {
		panic(fmt.Sprintf("lanczos: sbrDevice needs b2 >= 1, got %d", b2))
	}
	if b2 >= bw || n <= 2 {
		return bs
	}
	nb = max(1, min(nb, b2))
	h := bw - b2 + nb
	l := min(bw+h-1, n-1)
	band := uploadBandFull(be, bs, l)
	defer be.Free(band.v)
	before := devNrm2(be, band.v)

	// THE PIPELINE. Run one window at a time, the sweep is a chain of n^2/(nb*bw) small steps, each
	// a panel download, a host QR, an upload and half a dozen launches: latency, not arithmetic.
	// But a window of block column c at depth s only reads or writes rows and columns within
	// h + bw of itself, so it conflicts with block column c-1 at depths s, s+1 and s+2 and with
	// nothing deeper: block column c may start its window s as soon as c-1 has finished s+2.
	// Giving window (c, s) the time 3c + s therefore orders every conflicting pair as the
	// sequential sweep does, and all windows sharing a time — (c,s), (c-1,s+3), (c-2,s+6), ... —
	// touch disjoint data. They are factorized concurrently on the host and applied as batches,
	// which turns n^2/(nb*bw) chained steps into ~3n/nb. Since conflicting windows keep their
	// order and the others commute exactly, the result is the sequential sweep's.
	nch := 0
	for j := 0; j+b2+1 < n; j += nb {
		nch++
	}
	pc0, pcn := make([]int, nch), make([]int, nch) // each block column's current panel columns
	done := make([]bool, nch)
	for c := range nch {
		pc0[c], pcn[c] = c*nb, min(nb, n-c*nb)
	}
	wide := min(n, 2*bw+h)
	ySlot := nb * max(wide, s.rows)
	var vtt, y backend.Vector // per-window scratch, sized to the widest time step seen
	slots := 0
	defer func() {
		if slots > 0 {
			be.Free(vtt)
			be.Free(y)
		}
	}()

	type win struct {
		c, w, hr, k int
		first       bool
		c0, nc      int       // the column range the window's rows reach
		v, t        []float64 // the panel's reflectors, compact WY
		voff, toff  int       // where they sit in the step's upload
	}
	t0 := time.Now()
	last := t0
	cLow := 0
	for tau := 0; cLow < nch; tau++ {
		var act []*win
		for c := cLow; c < nch && 3*c <= tau; c++ {
			if done[c] {
				continue
			}
			st := tau - 3*c
			w := c*nb + b2 + st*bw
			if w >= n || min(h, n-w) <= 1 {
				done[c] = true
				continue
			}
			act = append(act, &win{c: c, w: w, hr: min(h, n-w), first: st == 0})
		}
		for cLow < nch && done[cLow] {
			cLow++
		}
		if len(act) == 0 {
			continue
		}

		// Panels home, one transfer each; QR concurrently.
		panels := make([][]float64, len(act))
		for i, a := range act {
			panels[i] = downloadBlock(be, band.block(a.w, a.hr, pc0[a.c], pcn[a.c]))
		}
		parallel.Chunks(len(act), parallel.ChunkWorkers(len(act)), func(_, lo, hi int) {
			for i := lo; i < hi; i++ {
				a := act[i]
				a.v, a.t, a.k = houseQR(panels[i], a.hr, pcn[a.c])
			}
		})
		live := act[:0]
		total := 0
		for _, a := range act {
			if a.k == 0 {
				done[a.c] = true // nothing left to annihilate: this block column's chase is over
				continue
			}
			a.voff, a.toff = total, total+len(a.v)
			total += len(a.v) + len(a.t)
			// The columns the window's rows reach: b2 to the left of a first window (everything
			// further left is already reduced), bw to the left of a chase window, bw to the right.
			reach := bw
			if a.first {
				reach = b2
			}
			a.c0 = max(0, a.w-reach)
			a.nc = min(n, a.w+a.hr+bw) - a.c0
			live = append(live, a)
		}
		act = live
		if len(act) == 0 {
			continue
		}
		if len(act) > slots {
			if slots > 0 {
				be.Free(vtt)
				be.Free(y)
			}
			slots = len(act) + 4
			vtt, y = be.Alloc(slots*h*nb), be.Alloc(slots*ySlot)
		}
		buf := make([]float64, total)
		for _, a := range act {
			copy(buf[a.voff:], a.v)
			copy(buf[a.toff:], a.t)
		}
		up := be.Upload(buf)

		// Windows of one shape go to the device as one batch. Away from the matrix's edges every
		// chase window has the same shape, so in practice a step is one batch plus stragglers.
		type shape struct{ hr, nc, k int }
		var order []shape
		groups := map[shape][]int{}
		for i, a := range act {
			key := shape{a.hr, a.nc, a.k}
			if _, ok := groups[key]; !ok {
				order = append(order, key)
			}
			groups[key] = append(groups[key], i)
		}
		for _, key := range order {
			idx := groups[key]
			m := len(idx)
			vv, tt, vt := make([]backend.BlockView, m), make([]backend.BlockView, m), make([]backend.BlockView, m)
			xr, yr := make([]backend.BlockView, m), make([]backend.BlockView, m)
			xc, yc := make([]backend.BlockView, m), make([]backend.BlockView, m)
			zw, ys := make([]backend.BlockView, m), make([]backend.BlockView, m)
			for q, i := range idx {
				a := act[i]
				hr, k := a.hr, a.k
				vv[q] = backend.BlockView{V: up.Slice(a.voff, hr*k), Rows: hr, Cols: k, Ld: hr}
				tt[q] = backend.BlockView{V: up.Slice(a.toff, k*k), Rows: k, Cols: k, Ld: k}
				vt[q] = backend.BlockView{V: vtt.Slice(i*h*nb, hr*k), Rows: hr, Cols: k, Ld: hr}
				xr[q] = band.block(a.w, hr, a.c0, a.nc)
				yr[q] = backend.BlockView{V: y.Slice(i*ySlot, k*a.nc), Rows: k, Cols: a.nc, Ld: k}
				xc[q] = band.block(a.c0, a.nc, a.w, hr)
				yc[q] = backend.BlockView{V: y.Slice(i*ySlot, a.nc*k), Rows: a.nc, Cols: k, Ld: a.nc}
				if s.live() {
					zw[q] = s.cols(s.cur, a.w, hr)
					ys[q] = backend.BlockView{V: y.Slice(i*ySlot, s.rows*k), Rows: s.rows, Cols: k, Ld: s.rows}
				}
			}
			// V Tᵀ, shared by all three updates below.
			sbrGemmBatch(be, false, true, 1, vv, tt, 0, vt)
			// Rows: X <- QᵀX = X - (V Tᵀ)(VᵀX).
			sbrGemmBatch(be, true, false, 1, vv, xr, 0, yr)
			sbrGemmBatch(be, false, false, -1, vt, yr, 1, xr)
			// Columns, over the same index range by symmetry: X <- XQ = X - (XV)(V Tᵀ)ᵀ.
			sbrGemmBatch(be, false, false, 1, xc, vv, 0, yc)
			sbrGemmBatch(be, false, true, -1, yc, vt, 1, xc)
			// The strip, right-multiplied like the columns.
			if s.live() {
				sbrGemmBatch(be, false, false, 1, zw, vv, 0, ys)
				sbrGemmBatch(be, false, true, -1, ys, vt, 1, zw)
			}
		}
		be.Free(up)
		for _, a := range act {
			pc0[a.c], pcn[a.c] = a.w, min(nb, a.hr)
		}
		if progress != nil && time.Since(last) >= sbrDevProgressEvery {
			progress(cLow*nb, n, time.Since(t0))
			last = time.Now()
		}
	}
	if progress != nil {
		progress(n, n, time.Since(t0))
	}

	// An orthogonal similarity preserves the Frobenius norm, and everything outside the new band
	// should now be roundoff. Both are checked, because the alternative way of finding out that a
	// window missed part of the matrix is a spectrum that is wrong in the third digit.
	after := devNrm2(be, band.v)
	out := band.downloadLower(b2)
	kept := 0.0
	for c := 0; c < n; c++ {
		col := out.data[c*(b2+1) : (c+1)*(b2+1)]
		kept += col[0] * col[0]
		for _, x := range col[1:] {
			kept += 2 * x * x
		}
	}
	kept = math.Sqrt(kept)
	// The second test is on the squares: what was dropped is sqrt(after^2 - kept^2), and comparing
	// the norms themselves would let a dropped entry of relative size 1e-5 through.
	// Written as !(ok) so that a NaN anywhere — which makes every comparison false — fails it too.
	if math.IsNaN(before) || math.IsInf(before, 0) {
		panic(fmt.Sprintf("lanczos: band reduction %d -> %d was handed a non-finite matrix "+
			"(Frobenius norm %g)", bw, b2, before))
	}
	if i := firstNonFinite(out.data); i >= 0 {
		panic(fmt.Sprintf("lanczos: band reduction %d -> %d produced a non-finite entry in column "+
			"%d of %d (Frobenius norm %.17g before, %.17g after)", bw, b2, i/(b2+1), n, before, after))
	}
	if !(math.Abs(after-before) <= 1e-9*before) || !(math.Abs(after*after-kept*kept) <= 1e-12*before*before) {
		panic(fmt.Sprintf("lanczos: band reduction %d -> %d lost the matrix: Frobenius norm %.17g "+
			"before, %.17g after, %.17g inside the new band", bw, b2, before, after, kept))
	}
	return out
}

// sbrDevProgressEvery is how often the sweep reports.
const sbrDevProgressEvery = time.Minute

// narrowProjectedGemm is stage 1 of the GEMM route: it narrows the projected matrix to
// half-bandwidth b2 and returns the narrowed matrix with the strip the reduction accumulated, in
// the accumulator's own layout, ready to be handed on as bandEigOpts.resumeZ.
//
// The block-tridiagonal reduction goes first when the blocks have the shape it needs: one QR per
// off-diagonal block halves the bandwidth at a cost linear in the dimension, where the sweep's is
// quadratic and proportional to the bandwidth it starts from. The sweep then does the rest in one
// pass. When deflation has left blocks the first reduction cannot use, the sweep starts from the
// full bandwidth instead — the same result for about twice the band work.
func narrowProjectedGemm(be backend.Backend, blocks []lmBlock, dim, b2 int, o bandEigOpts,
	bs bandStorage, phase func(name string, done, total int, elapsed time.Duration)) (bandStorage, []float64) {
	pool := parallel.NewFixedPool(1)
	defer pool.Close()
	so := o
	so.accel, so.gemm = nil, nil // this stage owns the strip on the host, then on `be`
	za := newZAccum(dim, so, pool)
	narrow := bs
	if blockQRReduceOK(blocks) {
		t0 := time.Now()
		narrow = blockQRReduce(copyBlocks(blocks), dim, za)
		if phase != nil {
			phase("blockqr", len(blocks), len(blocks), time.Since(t0))
		}
	} else {
		za.seed()
	}
	za.flush()
	if c := firstNonFiniteStrip(za.z, za.rows, za.ld, dim); c >= 0 {
		panic(fmt.Sprintf("lanczos: the block-tridiagonal reduction left a non-finite eigenvector "+
			"row in column %d of %d", c, dim))
	}
	if narrow.band > b2 {
		from := narrow.band
		var progress func(done, total int, elapsed time.Duration)
		if phase != nil {
			progress = func(done, total int, elapsed time.Duration) { phase("sbr", done, total, elapsed) }
		}
		s := newDevStrip(be, za.z, za.rows, za.ld, dim)
		narrow = sbrDevice(be, narrow, b2, b2, s, progress)
		if tight := s.download(); tight != nil {
			if i := firstNonFinite(tight); i >= 0 {
				panic(fmt.Sprintf("lanczos: band reduction %d -> %d left a non-finite eigenvector "+
					"row in column %d of %d", from, b2, i/max(za.rows, 1), dim))
			}
			parallel.Chunks(dim, parallel.ChunkWorkers(dim), func(_, lo, hi int) {
				for c := lo; c < hi; c++ {
					copy(za.z[c*za.ld:c*za.ld+za.rows], tight[c*za.rows:(c+1)*za.rows])
				}
			})
		}
		s.free()
	}
	return narrow, za.z
}

// sbrBatchMaxElems is the largest member, in elements of its biggest operand, that a time step's
// products are handed to the backend's batched GEMM for; larger members go one launch each.
//
// A batched GEMM exists to amortize launch latency over members too small to fill a device, and a
// vendor's implementation is tuned for exactly those. Whether it is also the right call for a
// member that fills the device on its own is a property of the library, not of this algorithm, so
// the crossover is a measured number rather than a principle. The default batches everything.
var sbrBatchMaxElems = math.MaxInt

// sbrGemmBatch applies one product to every window of a time step, batched or launch by launch
// according to sbrBatchMaxElems. The two are the same arithmetic.
func sbrGemmBatch(be backend.Backend, transA, transB bool, alpha float64, a, b []backend.BlockView,
	beta float64, c []backend.BlockView) {
	if len(a) == 0 {
		return
	}
	if big := max(a[0].Rows*a[0].Cols, b[0].Rows*b[0].Cols, c[0].Rows*c[0].Cols); big <= sbrBatchMaxElems {
		backend.GemmBatch(be, transA, transB, alpha, a, b, beta, c)
		return
	}
	for i := range a {
		be.Gemm(transA, transB, alpha, a[i], b[i], beta, c[i])
	}
}
