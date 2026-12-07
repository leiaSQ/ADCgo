package lanczos

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/leiaSQ/goHPC/backend"
)

// wyDense forms Q = I - V*T*Vᵀ as a dense m x m row-major matrix.
func wyDense(v, t []float64, m, k int) []float64 {
	q := make([]float64, m*m)
	for i := range m {
		q[i*m+i] = 1
	}
	for a := 0; a < k; a++ {
		for b := 0; b < k; b++ {
			tab := t[b*k+a]
			if tab == 0 {
				continue
			}
			for r := 0; r < m; r++ {
				x := v[a*m+r] * tab
				if x == 0 {
					continue
				}
				for c := 0; c < m; c++ {
					q[r*m+c] -= x * v[b*m+c]
				}
			}
		}
	}
	return q
}

// TestHouseQR checks the compact WY factor on tall, square, wide and rank-deficient panels: Q is
// orthogonal and QᵀA is upper triangular.
func TestHouseQR(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	for _, sh := range []struct{ m, n, zeroCol int }{
		{1, 1, -1}, {2, 1, -1}, {7, 3, -1}, {5, 5, -1}, {4, 9, -1}, {12, 4, 1}, {12, 4, 0}, {30, 8, 7},
	} {
		a := make([]float64, sh.m*sh.n)
		for i := range a {
			a[i] = rng.NormFloat64()
		}
		if sh.zeroCol >= 0 {
			clear(a[sh.zeroCol*sh.m : (sh.zeroCol+1)*sh.m])
		}
		a0 := append([]float64(nil), a...)
		v, tt, k := houseQR(a, sh.m, sh.n)
		if want := min(sh.m-1, sh.n); max(k, 0) != max(want, 0) {
			t.Fatalf("%dx%d: %d reflectors, want %d", sh.m, sh.n, k, want)
		}
		q := wyDense(v, tt, sh.m, max(k, 0))
		for i := 0; i < sh.m; i++ {
			for j := 0; j < sh.m; j++ {
				s := 0.0
				for r := 0; r < sh.m; r++ {
					s += q[r*sh.m+i] * q[r*sh.m+j]
				}
				if i == j {
					s -= 1
				}
				if math.Abs(s) > 1e-13 {
					t.Fatalf("%dx%d: (QᵀQ - I)[%d][%d] = %g", sh.m, sh.n, i, j, s)
				}
			}
		}
		for c := 0; c < sh.n; c++ {
			for r := c + 1; r < sh.m; r++ {
				s := 0.0
				for i := 0; i < sh.m; i++ {
					s += q[i*sh.m+r] * a0[c*sh.m+i]
				}
				if math.Abs(s) > 1e-12 {
					t.Fatalf("%dx%d: (QᵀA)[%d][%d] = %g, want 0", sh.m, sh.n, r, c, s)
				}
			}
		}
	}
}

// sbrShapes are the sweeps the tests run: nb == b2 and nb < b2, d below and above nb, narrowing by
// one, narrowing to tridiagonal, and matrices short enough that every window is clipped.
var sbrShapes = []struct{ n, bw, b2, nb int }{
	{40, 6, 3, 3}, {40, 6, 3, 1}, {57, 9, 4, 2}, {57, 9, 4, 4}, {60, 12, 2, 2}, {60, 12, 1, 1},
	{33, 7, 6, 3}, {64, 16, 8, 8}, {64, 16, 5, 5}, {23, 11, 3, 2}, {90, 5, 2, 2}, {12, 9, 4, 3},
	{50, 20, 16, 4}, {71, 13, 5, 3},
}

// TestSBRDeviceGeometry runs the sweep of sbrdev.go on a DENSE matrix, applying each window's Q to
// whole rows and whole columns, and asserts the three facts the banded implementation takes on
// trust because it only ever touches part of the matrix:
//
//   - when a window is about to be updated, its rows hold nothing left of `reach` columns before
//     the window (b2 for a first window, bw for a chase window) and nothing right of bw columns
//     past it — so restricting the update to that range loses nothing;
//   - no entry ever sits further than bw + h - 1 from the diagonal — so the allocated half-width
//     is enough;
//   - the sweep ends with half-bandwidth b2.
func TestSBRDeviceGeometry(t *testing.T) {
	const tiny = 1e-11
	for _, sh := range sbrShapes {
		t.Run(fmt.Sprintf("n=%d/%d->%d/nb=%d", sh.n, sh.bw, sh.b2, sh.nb), func(t *testing.T) {
			n, bw, b2, nb := sh.n, sh.bw, sh.b2, sh.nb
			M, _ := buildBanded(n, bw, int64(n*1000+bw*10+b2))
			a := M.Data
			h := bw - b2 + nb
			maxFill := func() int {
				f := 0
				for r := 0; r < n; r++ {
					for c := 0; c < n; c++ {
						if math.Abs(a[r*n+c]) > tiny {
							f = max(f, max(r-c, c-r))
						}
					}
				}
				return f
			}
			for j := 0; j+b2+1 < n; j += nb {
				pc0, pcn := j, min(nb, n-j)
				first := true
				for w := j + b2; w < n; w += bw {
					hr := min(h, n-w)
					if hr <= 1 {
						break
					}
					reach := bw
					if first {
						reach = b2
					}
					for r := w; r < w+hr; r++ {
						for c := 0; c < n; c++ {
							if (c < w-reach || c >= w+hr+bw) && math.Abs(a[r*n+c]) > tiny {
								t.Fatalf("window at %d (first=%v): row %d holds %g in column %d, "+
									"outside [%d,%d)", w, first, r, a[r*n+c], c, w-reach, w+hr+bw)
							}
						}
					}
					panel := make([]float64, hr*pcn)
					for c := 0; c < pcn; c++ {
						for r := 0; r < hr; r++ {
							panel[c*hr+r] = a[(w+r)*n+pc0+c]
						}
					}
					v, tt, k := houseQR(panel, hr, pcn)
					if k == 0 {
						break
					}
					q := wyDense(v, tt, hr, k)
					row := make([]float64, hr)
					for c := 0; c < n; c++ { // rows: A[W,:] <- QᵀA[W,:]
						for i := 0; i < hr; i++ {
							s := 0.0
							for r := 0; r < hr; r++ {
								s += q[r*hr+i] * a[(w+r)*n+c]
							}
							row[i] = s
						}
						for i := 0; i < hr; i++ {
							a[(w+i)*n+c] = row[i]
						}
					}
					for r := 0; r < n; r++ { // columns: A[:,W] <- A[:,W]Q
						for i := 0; i < hr; i++ {
							s := 0.0
							for c := 0; c < hr; c++ {
								s += a[r*n+w+c] * q[c*hr+i]
							}
							row[i] = s
						}
						copy(a[r*n+w:r*n+w+hr], row)
					}
					if f := maxFill(); f > bw+h-1 {
						t.Fatalf("window at %d: fill reaches distance %d, beyond bw+h-1 = %d", w, f, bw+h-1)
					}
					pc0, pcn, first = w, min(nb, hr), false
				}
			}
			if f := maxFill(); f > b2 {
				t.Fatalf("sweep ended with half-bandwidth %d, want %d", f, b2)
			}
		})
	}
}

// TestSBRDevice runs the banded implementation with the identity as its strip, so the strip comes
// back as the whole transform Q, and checks QᵀAQ against the narrowed matrix element by element.
func TestSBRDevice(t *testing.T) {
	be := backend.Gonum{}
	for _, sh := range sbrShapes {
		t.Run(fmt.Sprintf("n=%d/%d->%d/nb=%d", sh.n, sh.bw, sh.b2, sh.nb), func(t *testing.T) {
			n := sh.n
			M, bs := buildBanded(n, sh.bw, int64(n*77+sh.bw))
			id := make([]float64, n*n)
			for i := range n {
				id[i*n+i] = 1
			}
			s := newDevStrip(be, id, n, n, n)
			defer s.free()
			out := sbrDevice(be, bs, sh.b2, sh.nb, s, nil)
			if out.band != sh.b2 || out.dim != n {
				t.Fatalf("narrowed matrix is %d wide over %d, want %d over %d", out.band, out.dim, sh.b2, n)
			}
			q := s.download() // column-major: q[c*n+r] = Q[r][c]
			aq := make([]float64, n*n)
			for r := 0; r < n; r++ {
				for c := 0; c < n; c++ {
					sum := 0.0
					for k := 0; k < n; k++ {
						sum += M.At(r, k) * q[c*n+k]
					}
					aq[r*n+c] = sum
				}
			}
			worst, orth := 0.0, 0.0
			for i := 0; i < n; i++ {
				for j := 0; j < n; j++ {
					sum, dot := 0.0, 0.0
					for k := 0; k < n; k++ {
						sum += q[i*n+k] * aq[k*n+j]
						dot += q[i*n+k] * q[j*n+k]
					}
					worst = math.Max(worst, math.Abs(sum-sbAt(out, i, j)))
					if i == j {
						dot -= 1
					}
					orth = math.Max(orth, math.Abs(dot))
				}
			}
			if worst > 1e-11 || orth > 1e-12 {
				t.Fatalf("|QᵀAQ - narrowed| = %.3g, |QᵀQ - I| = %.3g", worst, orth)
			}
		})
	}
}

// TestSBRDeviceRejectsNonFinite: the sweep's own norm check compares with NaN, and every such
// comparison is false, so before the explicit finiteness test a NaN matrix went through it silently.
func TestSBRDeviceRejectsNonFinite(t *testing.T) {
	be := backend.Gonum{}
	const n, bw, b2 = 40, 9, 3
	_, bs := buildBanded(n, bw, 20261206)
	bs.set(17, 4, math.NaN())
	id := make([]float64, n*n)
	for i := range n {
		id[i*n+i] = 1
	}
	s := newDevStrip(be, id, n, n, n)
	defer s.free()
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("a NaN in the band came back as a narrowed matrix")
		}
		if msg := fmt.Sprint(r); !strings.Contains(msg, "non-finite matrix") {
			t.Fatalf("panic %q does not say the input was non-finite", msg)
		}
	}()
	sbrDevice(be, bs, b2, b2, s, nil)
}
