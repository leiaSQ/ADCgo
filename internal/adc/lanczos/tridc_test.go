package lanczos

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
	"testing"

	"gonum.org/v1/gonum/lapack"
	lapackgonum "gonum.org/v1/gonum/lapack/gonum"

	"github.com/leiaSQ/goHPC/backend"
)

// dcTestMatrix is one symmetric tridiagonal family the divide and conquer must survive. The list is
// the standard set of ways such a solver goes wrong: clusters (deflation by rotation), negligible
// rank-one weights (deflation by size), exact decoupling, torn elements of both signs, and roots
// that sit a relative 1e-15 from a pole.
type dcTestMatrix struct {
	name string
	gen  func(n int, rng *rand.Rand) (d, e []float64)
}

func dcTestMatrices() []dcTestMatrix {
	return []dcTestMatrix{
		{"random", func(n int, rng *rand.Rand) ([]float64, []float64) {
			d, e := make([]float64, n), make([]float64, n)
			for i := range d {
				d[i], e[i] = rng.NormFloat64(), rng.NormFloat64()
			}
			return d, e
		}},
		{"toeplitz", func(n int, _ *rand.Rand) ([]float64, []float64) {
			d, e := make([]float64, n), make([]float64, n)
			for i := range d {
				d[i], e[i] = 2, -1
			}
			return d, e
		}},
		{"wilkinson", func(n int, _ *rand.Rand) ([]float64, []float64) {
			d, e := make([]float64, n), make([]float64, n)
			for i := range d {
				d[i], e[i] = math.Abs(float64(i)-float64(n-1)/2), 1
			}
			return d, e
		}},
		{"glued", func(n int, _ *rand.Rand) ([]float64, []float64) {
			// Copies of a small Wilkinson matrix glued by 1e-9: eigenvalues agree to ~1e-18 in
			// pairs and triples across the glue, the case that defeats inverse iteration.
			d, e := make([]float64, n), make([]float64, n)
			const m = 11
			for i := range d {
				d[i], e[i] = math.Abs(float64(i%m)-float64(m-1)/2), 1
				if i%m == m-1 {
					e[i] = 1e-9
				}
			}
			return d, e
		}},
		{"identity", func(n int, _ *rand.Rand) ([]float64, []float64) {
			d, e := make([]float64, n), make([]float64, n)
			for i := range d {
				d[i] = 1
			}
			return d, e
		}},
		{"decoupled", func(n int, rng *rand.Rand) ([]float64, []float64) {
			d, e := make([]float64, n), make([]float64, n)
			for i := range d {
				d[i] = rng.NormFloat64()
				if i%3 != 0 {
					e[i] = rng.NormFloat64()
				}
			}
			return d, e
		}},
		{"graded", func(n int, rng *rand.Rand) ([]float64, []float64) {
			d, e := make([]float64, n), make([]float64, n)
			for i := range d {
				s := math.Pow(10, -12*float64(i)/float64(max(n-1, 1)))
				d[i], e[i] = s*(1+rng.Float64()), s*rng.NormFloat64()
			}
			return d, e
		}},
		{"ghosts", func(n int, rng *rand.Rand) ([]float64, []float64) {
			// What an unreorthogonalized Lanczos recurrence produces: the off-diagonals collapse
			// by orders of magnitude where a Ritz value has converged, and the spectrum repeats.
			d, e := make([]float64, n), make([]float64, n)
			for i := range d {
				d[i] = float64(i%7) + 1e-3*rng.NormFloat64()
				e[i] = math.Pow(10, -float64(rng.IntN(14))) * rng.NormFloat64()
			}
			return d, e
		}},
	}
}

// dcFull runs the divide and conquer with the identity as its strip, so the result is the whole
// eigenvector matrix, column-major, in column order.
func dcFull(t *testing.T, d, e []float64, leaf int) (vals, q []float64) {
	t.Helper()
	n := len(d)
	id := make([]float64, n*n)
	for i := range n {
		id[i*n+i] = 1
	}
	s := newDevStrip(backend.Gonum{}, id, n, n, n)
	defer s.free()
	vals, ok := tridiagStripDC(d, e, s, leaf)
	if !ok {
		t.Fatalf("tridiagStripDC reported failure")
	}
	return vals, s.download()
}

// tridiagNorm is the infinity norm of the tridiagonal, the scale every tolerance below is set by.
func tridiagNorm(d, e []float64) float64 {
	n, nrm := len(d), 0.0
	for i := range d {
		r := math.Abs(d[i])
		if i > 0 {
			r += math.Abs(e[i-1])
		}
		if i < n-1 {
			r += math.Abs(e[i])
		}
		nrm = math.Max(nrm, r)
	}
	return math.Max(nrm, math.SmallestNonzeroFloat64)
}

// TestTridiagStripDC checks the three properties that together pin an eigen-decomposition without
// reference to any eigenvector's sign or to the basis chosen inside a degenerate cluster:
// Q is orthogonal, T*Q = Q*L, and the eigenvalues match dense QL.
func TestTridiagStripDC(t *testing.T) {
	impl := lapackgonum.Implementation{}
	for _, tm := range dcTestMatrices() {
		for _, n := range []int{1, 2, 3, 5, 17, 64, 200, 331} {
			for _, leaf := range []int{1, 4, 25} {
				t.Run(fmt.Sprintf("%s/n=%d/leaf=%d", tm.name, n, leaf), func(t *testing.T) {
					rng := rand.New(rand.NewPCG(uint64(n), uint64(leaf)))
					d, e := tm.gen(n, rng)
					d0, e0 := append([]float64(nil), d...), append([]float64(nil), e...)
					vals, q := dcFull(t, d, e, leaf)
					for i := range d {
						if d[i] != d0[i] || e[i] != e0[i] {
							t.Fatalf("tridiagStripDC modified its input at %d", i)
						}
					}
					nrm := tridiagNorm(d, e)
					tol := 64 * float64(n) * dcEps

					// Orthogonality.
					worst := 0.0
					for a := 0; a < n; a++ {
						for b := a; b < n; b++ {
							s := 0.0
							for i := 0; i < n; i++ {
								s += q[a*n+i] * q[b*n+i]
							}
							if a == b {
								s -= 1
							}
							worst = math.Max(worst, math.Abs(s))
						}
					}
					if worst > tol {
						t.Errorf("|QᵀQ - I| = %.3g, want <= %.3g", worst, tol)
					}

					// Residual.
					worst = 0
					for c := 0; c < n; c++ {
						for i := 0; i < n; i++ {
							r := (d[i] - vals[c]) * q[c*n+i]
							if i > 0 {
								r += e[i-1] * q[c*n+i-1]
							}
							if i < n-1 {
								r += e[i] * q[c*n+i+1]
							}
							worst = math.Max(worst, math.Abs(r))
						}
					}
					if worst > tol*nrm {
						t.Errorf("|TQ - QL| = %.3g, want <= %.3g", worst, tol*nrm)
					}

					// Eigenvalues against dense QL.
					ref, er := append([]float64(nil), d...), append([]float64(nil), e...)
					if n > 1 && !impl.Dsteqr(lapack.EVCompNone, n, ref, er[:n-1], nil, 1, make([]float64, 1)) {
						t.Fatalf("reference Dsteqr failed")
					}
					got := append([]float64(nil), vals...)
					sort.Float64s(got)
					sort.Float64s(ref)
					for i := range got {
						if math.Abs(got[i]-ref[i]) > tol*nrm {
							t.Errorf("eigenvalue %d: %.17g, reference %.17g", i, got[i], ref[i])
							break
						}
					}
				})
			}
		}
	}
}

// TestTridiagStripDCPartialStrip is the property production relies on: a strip holding only some
// rows of a transform comes out as those same rows of the full result, for an arbitrary (here
// random, non-orthogonal) starting strip with a padded leading dimension.
func TestTridiagStripDCPartialStrip(t *testing.T) {
	const n, rows, ld = 150, 5, 8
	rng := rand.New(rand.NewPCG(7, 11))
	for _, tm := range dcTestMatrices() {
		t.Run(tm.name, func(t *testing.T) {
			d, e := tm.gen(n, rng)
			vals, q := dcFull(t, d, e, 9)
			z := make([]float64, ld*n)
			for j := range n {
				for r := range rows {
					z[j*ld+r] = rng.NormFloat64()
				}
				for r := rows; r < ld; r++ {
					z[j*ld+r] = math.NaN() // padding must never be read
				}
			}
			s := newDevStrip(backend.Gonum{}, z, rows, ld, n)
			defer s.free()
			vals2, ok := tridiagStripDC(d, e, s, 9)
			if !ok {
				t.Fatalf("tridiagStripDC reported failure")
			}
			got := s.download()
			for c := range n {
				if vals2[c] != vals[c] {
					t.Fatalf("eigenvalue %d differs between strips: %g vs %g", c, vals2[c], vals[c])
				}
				for r := range rows {
					want := 0.0
					for i := range n {
						want += z[i*ld+r] * q[c*n+i]
					}
					if math.Abs(got[c*rows+r]-want) > 1e-11 {
						t.Fatalf("strip[%d][%d] = %.15g, want %.15g", r, c, got[c*rows+r], want)
					}
				}
			}
		})
	}
}

// TestSecularRoot checks the root finder directly on problems whose roots crowd their poles, where
// a residual test alone would pass a root that is useless for the eigenvector formula.
func TestSecularRoot(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 5))
	for _, k := range []int{1, 2, 3, 10, 200} {
		for trial := 0; trial < 20; trial++ {
			d, z2 := make([]float64, k), make([]float64, k)
			x := 0.0
			for i := range d {
				x += math.Pow(10, -float64(rng.IntN(10))) * (0.1 + rng.Float64())
				d[i] = x
				z2[i] = math.Pow(10, -float64(rng.IntN(25))) * (0.1 + rng.Float64())
			}
			rho := math.Pow(10, float64(rng.IntN(7)-3))
			delta := make([]float64, k)
			sum := 0.0
			for _, v := range z2 {
				sum += v
			}
			for j := 0; j < k; j++ {
				o, tau := secularRoot(d, z2, rho, j, delta)
				// Interlacing, stated on the offset so it is exact.
				switch {
				case o == j && tau > 0 && (j == k-1 || tau <= (d[j+1]-d[j])*(0.5+1e-12)):
				case o == j+1 && tau < 0 && -tau <= (d[j+1]-d[j])*(0.5+1e-12):
				default:
					t.Fatalf("k=%d root %d: origin %d offset %g is outside its interval", k, j, o, tau)
				}
				if j == k-1 && tau > rho*sum*(1+1e-12) {
					t.Fatalf("k=%d last root offset %g exceeds rho*|z|^2 = %g", k, tau, rho*sum)
				}
				// Residual relative to the size of the terms it is the sum of.
				f, scale := 1.0, 1.0
				for i := range d {
					q := rho * z2[i] / ((d[i] - d[o]) - tau)
					f += q
					scale += math.Abs(q)
				}
				if math.Abs(f) > 1e-10*scale {
					t.Fatalf("k=%d root %d: residual %g against scale %g", k, j, f, scale)
				}
			}
		}
	}
}
