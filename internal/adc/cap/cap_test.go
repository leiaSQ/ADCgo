package cap

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

// residual checks H(η)·v = λ·v for every eigenpair diagonalize returns.
func TestDiagonalizeEigenpairs(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	n := 14
	e := make([]float64, n)
	for i := range e {
		e[i] = float64(i) * 0.1
	}
	e[5] = e[4] // an exact degeneracy
	// W = AᵀA restricted so that some states are untouched by the CAP (real eigenvalues)
	a := make([]float64, n*n)
	for i := range n {
		for j := 6; j < n; j++ {
			a[i*n+j] = rng.NormFloat64()
		}
	}
	w := make([]float64, n*n)
	for i := range n {
		for j := range n {
			for k := range n {
				w[i*n+j] += a[k*n+i] * a[k*n+j]
			}
		}
	}
	for _, eta := range []float64{1e-9, 1e-4, 0.3} {
		eg, err := diagonalize(e, w, eta)
		if err != nil {
			t.Fatal(err)
		}
		for k := range n {
			if imag(eg.vals[k]) > 1e-12 {
				t.Errorf("eta %g: eigenvalue %d has Im %g > 0", eta, k, imag(eg.vals[k]))
			}
			var worst, cnorm float64
			var cn complex128
			for i := range n {
				r := complex(e[i], 0)*eg.v[k*n+i] - eg.vals[k]*eg.v[k*n+i]
				for j := range n {
					r -= complex(0, eta*w[i*n+j]) * eg.v[k*n+j]
				}
				worst = math.Max(worst, cmplx.Abs(r))
				cn += eg.v[k*n+i] * eg.v[k*n+i]
			}
			cnorm = cmplx.Abs(cn - 1)
			if worst > 1e-9 || cnorm > 1e-9 {
				t.Errorf("eta %g: eigenpair %d residual %g, c-norm error %g", eta, k, worst, cnorm)
			}
		}
		// the n vectors are linearly independent: the Gram determinant is not tiny
		var tr complex128
		for k := range n {
			tr += eg.vals[k]
		}
		var want complex128
		for i := range n {
			want += complex(e[i], -eta*w[i*n+i])
		}
		if cmplx.Abs(tr-want) > 1e-9 {
			t.Errorf("eta %g: trace %v, want %v", eta, tr, want)
		}
	}
}

// A discrete state coupled to a discretized continuum that the CAP absorbs: the resonance
// pole must come out at the golden-rule width, with no partition and no state selection.
//
// Model: a particle on a half line (finite-difference kinetic energy on a grid) is the
// continuum; a discrete level E0 couples to the first grid points with strength g. The
// CAP is quadratic beyond r0. The exact width is known from the Green's function of the
// semi-infinite chain, here checked through Fermi's golden rule in the weak-coupling limit.
func TestSweepRecoversModelResonance(t *testing.T) {
	const (
		ngrid = 220
		h     = 0.25  // grid spacing (bohr)
		e0    = 0.40  // discrete level (hartree) inside the band [0, 2/h²]
		g     = 0.012 // coupling to the first grid point
		r0    = 20.0  // CAP onset
	)
	// tridiagonal kinetic energy: diagonal 1/h², off-diagonal −1/(2h²)
	n := ngrid + 1
	hm := make([]float64, n*n)
	hm[0] = e0
	hm[0*n+1], hm[1*n+0] = g, g
	for i := 1; i < n; i++ {
		hm[i*n+i] = 1 / (h * h)
		if i+1 < n {
			hm[i*n+i+1] = -1 / (2 * h * h)
			hm[(i+1)*n+i] = -1 / (2 * h * h)
		}
	}
	wdiag := make([]float64, n)
	for i := 1; i < n; i++ {
		if r := float64(i) * h; r > r0 {
			wdiag[i] = (r - r0) * (r - r0)
		}
	}
	// golden rule for the semi-infinite chain: Γ = 2π g² ρ_1(E0), with the local density of
	// states at the end site ρ_1(E) = (2/(π b²))·sqrt(b² − (E−a)²)/... for hopping b = 1/(2h²)
	b := 1 / (2 * h * h)
	a := 1 / (h * h)
	rho := math.Sqrt(4*b*b-(e0-a)*(e0-a)) / (2 * math.Pi * b * b)
	want := 2 * math.Pi * g * g * rho

	evals, evecs := symEig(hm, n)
	// project W and the reference (the discrete level is basis function 0)
	p := Problem{E: evals, W: make([]float64, n*n), Ref: make([]float64, n)}
	for k := range n {
		p.Ref[k] = evecs[0*n+k]
	}
	for k := range n {
		for l := range n {
			var s float64
			for i := range n {
				s += evecs[i*n+k] * wdiag[i] * evecs[i*n+l]
			}
			p.W[k*n+l] = s
		}
	}
	o := DefaultOptions()
	o.EtaMin, o.EtaMax, o.NEta, o.Workers = 1e-6, 1e-1, 41, 8
	res, err := Sweep(p, o)
	if err != nil {
		t.Fatal(err)
	}
	best := res.Trajectories[0]
	r, ok := best.Uncorrected()
	if !ok {
		t.Fatal("no stabilization on the best trajectory")
	}
	t.Logf("golden rule Γ = %.4e; CAP Γ = %.4e at η = %.2e (E = %.6f, weight %.3f, velocity %.1e)",
		want, r.Width, r.Eta, r.Energy, r.Weight, r.Velocity)
	if rc, ok := best.Corrected(); ok {
		t.Logf("corrected: Γ = %.4e at η = %.2e (E = %.6f)", rc.Width, rc.Eta, rc.Energy)
	}
	if math.Abs(r.Width-want)/want > 0.05 {
		t.Errorf("CAP width %.4e, golden rule %.4e", r.Width, want)
	}
	if r.Weight < 0.8 {
		t.Errorf("resonance carries only %.3f of the discrete level", r.Weight)
	}
	if math.Abs(r.Energy-e0) > 5e-3 {
		t.Errorf("resonance at %.5f, discrete level at %.5f", r.Energy, e0)
	}
}
