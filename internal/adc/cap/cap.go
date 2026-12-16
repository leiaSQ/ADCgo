// Package cap finds decaying states as complex poles of the ADC secular matrix with a
// complex absorbing potential (CAP), as an independent check of the Fano widths.
//
// The CAP Hamiltonian is H(η) = M − iη·W, with M the real symmetric secular matrix and W the
// positive semidefinite ISR matrix of a box potential that is zero inside the molecule
// (Riss & Meyer, J. Phys. B 26, 4503 (1993)). A resonance is an eigenvalue E(η) = E_r − iΓ/2
// that stops moving in η once the CAP absorbs the outgoing electron: the stabilization point
// is the minimum of the logarithmic velocity |η dE/dη|.
//
// What makes this a useful check of -fano is what it does NOT need. There is no Q/P
// partition, no choice of open channels and no selection of |Φ⟩ among bound-space roots:
// in the complex spectrum the discretized continuum moves into the lower half plane and
// the decaying state is the pole that collects the vacancy's weight and stabilizes.
//
// The solve mirrors theADCcode's subspaceCAP (cap_main.f90): W is projected onto real
// eigenvectors of M in an energy window, and the small complex symmetric matrix
// diag(E) − iη·W is diagonalized for each η. Nothing here knows about ADC: the inputs
// are the window's eigenvalues, the projected W, and each window state's coefficient on
// a reference configuration.
package cap

import (
	"fmt"
	"math"
	"math/cmplx"
	"sort"
	"sync"

	"gonum.org/v1/gonum/mat"
)

// Problem is the CAP eigenproblem in a basis of real eigenvectors of the secular matrix.
type Problem struct {
	E   []float64 // eigenvalues of M in the window (hartree), ascending
	W   []float64 // n×n row-major projection of the CAP onto those eigenvectors, symmetric
	Ref []float64 // coefficient of each window state on the reference configuration
}

// Options controls the η sweep.
type Options struct {
	EtaMin, EtaMax float64 // CAP strengths swept, logarithmically spaced
	NEta           int
	Workers        int // concurrent diagonalizations (0 = 1)
}

// DefaultOptions sweeps six decades, which covers the stabilization region of a box CAP
// in atomic units for both diffuse valence resonances and compact core ones.
func DefaultOptions() Options {
	return Options{EtaMin: 1e-7, EtaMax: 1e-1, NEta: 73}
}

// Point is one eigenvalue of H(η) on a trajectory.
type Point struct {
	Eta      float64    `json:"eta"`
	E        complex128 `json:"-"`
	Re       float64    `json:"re"`       // hartree
	Im       float64    `json:"im"`       // hartree, ≤ 0
	Weight   float64    `json:"weight"`   // |c-product weight| on the reference configuration
	Velocity float64    `json:"velocity"` // |η dE/dη| (hartree)
	// The first-order corrected energy E − η dE/dη (Riss & Meyer), which removes the CAP's
	// own leading perturbation of the pole, and its velocity.
	CorrRe       float64 `json:"corr_re"`
	CorrIm       float64 `json:"corr_im"`
	CorrVelocity float64 `json:"corr_velocity"`
}

// Trajectory is one eigenvalue followed through η by eigenvector overlap.
type Trajectory struct {
	Points []Point `json:"points"`
	// Stab and CorrStab index the stabilization points of the uncorrected and corrected
	// trajectories (−1 when the velocity has no interior minimum).
	Stab     int `json:"stab"`
	CorrStab int `json:"corr_stab"`
	// Score ranks trajectories as the decaying state: the reference weight at the
	// stabilization point.
	Score float64 `json:"score"`
}

// Resonance is a pole read off a trajectory at a stabilization point.
type Resonance struct {
	Energy   float64 `json:"energy_hartree"`
	Width    float64 `json:"width_hartree"` // Γ = −2 Im E
	Eta      float64 `json:"eta"`
	Velocity float64 `json:"velocity_hartree"` // |η dE/dη| there: the residual CAP dependence
	Weight   float64 `json:"weight"`
}

// Result is a completed sweep.
type Result struct {
	Etas         []float64    `json:"etas"`
	Trajectories []Trajectory `json:"trajectories"` // ranked, best candidate first
	NStates      int          `json:"n_states"`
}

// Uncorrected and Corrected read a trajectory's resonance at its stabilization points.
func (t Trajectory) Uncorrected() (Resonance, bool) {
	if t.Stab < 0 {
		return Resonance{}, false
	}
	p := t.Points[t.Stab]
	return Resonance{Energy: p.Re, Width: -2 * p.Im, Eta: p.Eta, Velocity: p.Velocity, Weight: p.Weight}, true
}

func (t Trajectory) Corrected() (Resonance, bool) {
	if t.CorrStab < 0 {
		return Resonance{}, false
	}
	p := t.Points[t.CorrStab]
	return Resonance{Energy: p.CorrRe, Width: -2 * p.CorrIm, Eta: p.Eta, Velocity: p.CorrVelocity, Weight: p.Weight}, true
}

// eigen is one diagonalization of H(η): eigenvalues and c-normalized right eigenvectors,
// vᵀv = 1 without conjugation. Eigenvector k is the contiguous slice v[k*n : (k+1)*n].
type eigen struct {
	vals []complex128
	v    []complex128
}

// Sweep diagonalizes H(η) over the η grid, links eigenvalues into trajectories by maximal
// c-product overlap of consecutive eigenvectors, and ranks the trajectories by how much of
// the reference configuration they carry where they stabilize.
func Sweep(p Problem, o Options) (*Result, error) {
	n := len(p.E)
	if n == 0 {
		return nil, fmt.Errorf("cap: empty window")
	}
	if len(p.W) != n*n || len(p.Ref) != n {
		return nil, fmt.Errorf("cap: W has %d entries and Ref %d for %d states", len(p.W), len(p.Ref), n)
	}
	if o.NEta < 5 || o.EtaMin <= 0 || o.EtaMax <= o.EtaMin {
		return nil, fmt.Errorf("cap: need at least 5 strengths with 0 < eta-min < eta-max")
	}
	etas := make([]float64, o.NEta)
	for k := range etas {
		etas[k] = o.EtaMin * math.Pow(o.EtaMax/o.EtaMin, float64(k)/float64(o.NEta-1))
	}

	eigs := make([]eigen, len(etas))
	errs := make([]error, len(etas))
	workers := max(o.Workers, 1)
	sem := make(chan struct{}, workers)
	var wg sync.WaitGroup
	for k := range etas {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			eigs[k], errs[k] = diagonalize(p.E, p.W, etas[k])
		}()
	}
	wg.Wait()
	for k, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("cap: eta = %g: %w", etas[k], err)
		}
	}

	// Link: perm[k][t] is the eigenvalue index of trajectory t at η_k. Trajectories are
	// labelled by their index at the smallest η, where they are the real eigenstates. Each
	// step's matching depends only on its two neighbouring diagonalizations, so the steps
	// are matched concurrently and composed afterwards.
	ident := make([]int, n)
	for t := range n {
		ident[t] = t
	}
	steps := make([][]int, len(etas))
	for k := 1; k < len(etas); k++ {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			steps[k] = link(eigs[k-1], eigs[k], ident, n)
		}()
	}
	wg.Wait()
	perm := make([][]int, len(etas))
	perm[0] = ident
	for k := 1; k < len(etas); k++ {
		perm[k] = make([]int, n)
		for t := range n {
			perm[k][t] = steps[k][perm[k-1][t]]
		}
	}

	res := &Result{Etas: etas, NStates: n, Trajectories: make([]Trajectory, n)}
	lnStep := math.Log(etas[1] / etas[0])
	for t := range n {
		pts := make([]Point, len(etas))
		for k := range etas {
			j := perm[k][t]
			e := eigs[k].vals[j]
			var c complex128
			for i := range n {
				c += complex(p.Ref[i], 0) * eigs[k].v[j*n+i]
			}
			pts[k] = Point{Eta: etas[k], E: e, Re: real(e), Im: imag(e), Weight: cmplx.Abs(c * c)}
		}
		// η dE/dη = dE/d ln η by central differences on the logarithmic grid
		d := logDerivative(func(k int) complex128 { return pts[k].E }, len(pts), lnStep)
		corr := make([]complex128, len(pts))
		for k := range pts {
			pts[k].Velocity = cmplx.Abs(d[k])
			corr[k] = pts[k].E - d[k]
			pts[k].CorrRe, pts[k].CorrIm = real(corr[k]), imag(corr[k])
		}
		dc := logDerivative(func(k int) complex128 { return corr[k] }, len(pts), lnStep)
		for k := range pts {
			pts[k].CorrVelocity = cmplx.Abs(dc[k])
		}
		tr := Trajectory{Points: pts}
		tr.Stab = stabilization(pts, func(q Point) (float64, float64) { return q.Velocity, -2 * q.Im })
		tr.CorrStab = stabilization(pts, func(q Point) (float64, float64) { return q.CorrVelocity, -2 * q.CorrIm })
		if tr.Stab >= 0 {
			tr.Score = pts[tr.Stab].Weight
		}
		res.Trajectories[t] = tr
	}
	sort.SliceStable(res.Trajectories, func(a, b int) bool {
		return res.Trajectories[a].Score > res.Trajectories[b].Score
	})
	return res, nil
}

// logDerivative is df/d(ln η) on a uniform logarithmic grid: central differences inside,
// one-sided at the ends.
func logDerivative(f func(int) complex128, n int, h float64) []complex128 {
	d := make([]complex128, n)
	for k := range n {
		switch k {
		case 0:
			d[k] = (f(1) - f(0)) / complex(h, 0)
		case n - 1:
			d[k] = (f(n-1) - f(n-2)) / complex(h, 0)
		default:
			d[k] = (f(k+1) - f(k-1)) / complex(2*h, 0)
		}
	}
	return d
}

// stabilization returns the interior local minimum of the velocity at which the pole has
// left the real axis, or −1. A trajectory that never acquires a width (a bound state the
// CAP does not reach) has its smallest velocity at η → 0, which is not a stabilization:
// only minima with a width above the numerical floor count, and among several the one
// with the smallest velocity relative to its own width.
func stabilization(pts []Point, at func(Point) (velocity, width float64)) int {
	const widthFloor = 1e-9 // hartree: below this −2·Im is the CAP's numerical zero
	best, bestVal := -1, math.Inf(1)
	for k := 2; k < len(pts)-2; k++ {
		v, width := at(pts[k])
		vl, _ := at(pts[k-1])
		vr, _ := at(pts[k+1])
		if v > vl || v > vr || width < widthFloor {
			continue
		}
		if rel := v / width; rel < bestVal {
			best, bestVal = k, rel
		}
	}
	return best
}

// link matches the eigenvectors of two consecutive strengths. For a complex symmetric
// matrix the eigenvectors are c-orthogonal, so |uᵀv| is close to 1 for the continuation
// of a state and small otherwise. The assignment is greedy on the sorted overlaps, which
// is exact whenever the steps in η are small enough for the overlaps to be near a
// permutation matrix.
func link(a, b eigen, prev []int, n int) []int {
	type pair struct {
		t, j int
		s    float64
	}
	pairs := make([]pair, 0, n*4)
	// overlap of trajectory t (eigenvector prev[t] of a) with eigenvector j of b
	for t := range n {
		va := a.v[prev[t]*n : (prev[t]+1)*n]
		for j := range n {
			vb := b.v[j*n : (j+1)*n]
			var s complex128
			for i, x := range va {
				s += x * vb[i]
			}
			if ab := cmplx.Abs(s); ab > 0.05 {
				pairs = append(pairs, pair{t, j, ab})
			}
		}
	}
	sort.Slice(pairs, func(x, y int) bool { return pairs[x].s > pairs[y].s })
	out := make([]int, n)
	for t := range out {
		out[t] = -1
	}
	used := make([]bool, n)
	for _, pr := range pairs {
		if out[pr.t] < 0 && !used[pr.j] {
			out[pr.t], used[pr.j] = pr.j, true
		}
	}
	// leftovers (overlaps all below the cut): pair them by nearest eigenvalue
	for t := range out {
		if out[t] >= 0 {
			continue
		}
		bestJ, bestD := -1, math.Inf(1)
		for j := range n {
			if used[j] {
				continue
			}
			if d := cmplx.Abs(b.vals[j] - a.vals[prev[t]]); d < bestD {
				bestJ, bestD = j, d
			}
		}
		out[t], used[bestJ] = bestJ, true
	}
	return out
}

// diagonalize is the complex symmetric eigensolver in use: gonum by default, LAPACK's
// zgeev under the caplapack build tag (lapack_cgo.go), which is some 50 times faster.
var diagonalize = diagonalizeGonum

// Engine names the complex eigensolver in use.
var Engine = "gonum (real embedding)"

// cNormalize scales each eigenvector v[k*n:(k+1)*n] to unit c-norm, vᵀv = 1.
func cNormalize(v []complex128, n int) {
	for k := range n {
		var norm complex128
		var herm float64
		for i := range n {
			x := v[k*n+i]
			norm += x * x
			herm += real(x)*real(x) + imag(x)*imag(x)
		}
		s := cmplx.Sqrt(norm)
		if cmplx.Abs(s) < 1e-150 {
			s = complex(math.Sqrt(herm), 0) // self-orthogonal (exceptional point)
		}
		for i := range n {
			v[k*n+i] /= s
		}
	}
}

// diagonalizeGonum returns the eigenpairs of the complex symmetric matrix diag(e) − iη·w
// with gonum alone (the default build).
//
// gonum has no complex eigensolver, so the n×n complex problem A + iB is embedded in the
// 2n×2n real matrix [[A, −B], [B, A]], whose spectrum is that of H = A + iB together with
// its complex conjugate. An eigenvector (x, y) of the embedding belongs to H as (v, −iv)
// and to conj(H) as (u, +iu), so v = (x + iy)/2 projects out the H part and annihilates
// the conjugate part. Where an eigenvalue is real to rounding (a state the CAP does not
// reach) the two halves are degenerate and the solver returns arbitrary real mixtures;
// the projection still yields eigenvectors of H, twice over, and the duplicates are
// removed by Gram-Schmidt among projected vectors of equal eigenvalue.
func diagonalizeGonum(e, w []float64, eta float64) (eigen, error) {
	n := len(e)
	m := mat.NewDense(2*n, 2*n, nil)
	for i := range n {
		m.Set(i, i, e[i])
		m.Set(n+i, n+i, e[i])
		for j := range n {
			b := -eta * w[i*n+j]
			m.Set(i, n+j, -b)
			m.Set(n+i, j, b)
		}
	}
	var eig mat.Eigen
	if !eig.Factorize(m, mat.EigenRight) {
		return eigen{}, fmt.Errorf("eigendecomposition did not converge")
	}
	vals := eig.Values(nil)
	var vecs mat.CDense
	eig.VectorsTo(&vecs)

	// projected vectors and the share of each embedding eigenvector that belongs to H
	type cand struct {
		k     int
		share float64
		v     []complex128
	}
	cands := make([]cand, 2*n)
	for k := range 2 * n {
		v := make([]complex128, n)
		var num, den float64
		for i := range n {
			x, y := vecs.At(i, k), vecs.At(n+i, k)
			v[i] = (x + complex(0, 1)*y) / 2
			num += real(v[i])*real(v[i]) + imag(v[i])*imag(v[i])
			den += real(x)*real(x) + imag(x)*imag(x) + real(y)*real(y) + imag(y)*imag(y)
		}
		cands[k] = cand{k, 2 * num / den, v}
	}
	sort.Slice(cands, func(a, b int) bool { return cands[a].share > cands[b].share })

	scale := 1.0
	for _, x := range e {
		scale = math.Max(scale, math.Abs(x))
	}
	degTol := 1e-9 * scale
	kept := make([]cand, 0, n)
	for _, c := range cands {
		if len(kept) == n {
			break
		}
		if c.share < 1e-6 {
			break
		}
		// Gram-Schmidt (Hermitian) against accepted vectors of the same eigenvalue
		norm0 := hermNorm(c.v)
		for _, a := range kept {
			if cmplx.Abs(vals[a.k]-vals[c.k]) > degTol && cmplx.Abs(vals[a.k]-cmplx.Conj(vals[c.k])) > degTol {
				continue
			}
			var dot complex128
			for i := range n {
				dot += cmplx.Conj(a.v[i]) * c.v[i]
			}
			na := hermNorm(a.v)
			for i := range n {
				c.v[i] -= dot / complex(na*na, 0) * a.v[i]
			}
		}
		if hermNorm(c.v) < 0.1*norm0 {
			continue // the duplicate of a degenerate pair
		}
		kept = append(kept, c)
	}
	if len(kept) != n {
		return eigen{}, fmt.Errorf("separated %d of %d eigenvectors from the real embedding", len(kept), n)
	}
	sort.Slice(kept, func(a, b int) bool { return real(vals[kept[a].k]) < real(vals[kept[b].k]) })
	out := eigen{vals: make([]complex128, n), v: make([]complex128, n*n)}
	for col, c := range kept {
		// the conjugate half has Im > 0; an H eigenvalue never does (W is positive semidefinite)
		lam := vals[c.k]
		if imag(lam) > 0 {
			lam = cmplx.Conj(lam)
		}
		out.vals[col] = lam
		for i := range n {
			out.v[col*n+i] = c.v[i]
		}
	}
	cNormalize(out.v, n)
	return out, nil
}

func hermNorm(v []complex128) float64 {
	var s float64
	for _, x := range v {
		s += real(x)*real(x) + imag(x)*imag(x)
	}
	return math.Sqrt(s)
}
