package lanczos

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/leiaSQ/ADCgo/internal/adc/dip"
	"github.com/leiaSQ/goHPC/backend"
)

// TestLowMemProbe logs the H2O sector geometry, so the Mode A/B tolerances below are chosen
// against real dimensions rather than guesses.
func TestLowMemProbe(t *testing.T) {
	for _, spin := range []dip.Spin{dip.Singlet, dip.Triplet} {
		mx := buildH2O(t, spin)
		t.Logf("spin=%d: n=%d main=%d", spin, mx.Size(), mx.MainBlockSize())
	}
}

// TestSolveLowMemModeB_MatchesDense: the faithful block=main short-recurrence solve
// (Tarantelli gate + banded eigensolver) reproduces the dense main-weighted spectrum.
func TestSolveLowMemModeB_MatchesDense(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping heavy low-memory Lanczos test in -short mode")
	}
	be := backend.Gonum{}
	const tolE, tolPS = 5e-3, 5.0
	for _, spin := range []dip.Spin{dip.Singlet, dip.Triplet} {
		mx := buildH2O(t, spin)
		ref := denseMainStates(mx, 65)
		// LowMemBlock 0 → block = main → Mode B (dip.Matrix is a SatelliteOperator).
		res := SolveLowMem(mx, be, Options{MaxBlocks: 24})
		matchMainLines(t, "modeB spin="+spinName(spin), res, ref, tolE, tolPS)
	}
}

// TestSolveLowMemModeA_Sound: the small-block, device-frugal full-reorth mode is numerically
// sound — every non-spurious Ritz value it returns is a genuine eigenvalue, and the pole
// strengths of the main lines it does reach are correct. It is NOT tested for completeness:
// a block smaller than the main space cannot span every pole-carrying direction, so some main
// lines are unreachable by construction (that is the documented Mode A trade-off, and why the
// faithful production path is Mode B with block = main). Here we assert correctness of what it
// returns and that it recovers the reachable main lines' strengths.
func TestSolveLowMemModeA_Sound(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping heavy low-memory Lanczos test in -short mode")
	}
	be := backend.Gonum{}
	const tolE, tolPS = 5e-3, 5.0
	for _, spin := range []dip.Spin{dip.Singlet, dip.Triplet} {
		mx := buildH2O(t, spin)
		M := mx.BuildMatrix()
		dense, _ := be.SymEig(M)
		res := SolveLowMem(mx, be, Options{MaxBlocks: 120, LowMemBlock: 5})

		// Soundness: every returned root lies close to some dense eigenvalue — no ghosts leak
		// through. Full reorthogonalization makes every Ritz value a valid Rayleigh quotient,
		// so unconverged interior values sit within convergence tolerance (~1e-4) of a true
		// eigenvalue; a genuine ghost would be O(0.1) off. 5e-3 separates the two.
		for k := range res.Values {
			best := math.Inf(1)
			for _, e := range dense {
				if d := math.Abs(res.Values[k] - e); d < best {
					best = d
				}
			}
			if best > 5e-3 {
				t.Errorf("modeA %s: Ritz value %.6f is far from any dense eigenvalue (Δ=%.2e) — ghost leak",
					spinName(spin), res.Values[k], best)
			}
		}

		// Pole strengths correct for the reachable main lines.
		ref := denseMainStates(mx, 65)
		reached := 0
		for _, d := range ref {
			bestErr, bestPS := math.Inf(1), 0.0
			for k := range res.Values {
				if e := math.Abs(res.Values[k] - d.e); e < bestErr {
					bestErr, bestPS = e, res.PS[k]
				}
			}
			if bestErr > tolE {
				continue // unreachable from this small start block — expected
			}
			reached++
			if math.Abs(bestPS-d.ps) > tolPS {
				t.Errorf("modeA %s: reached state %.4f Ha ps dense=%.2f lowmem=%.2f",
					spinName(spin), d.e, d.ps, bestPS)
			}
		}
		if reached == 0 {
			t.Errorf("modeA %s: reached no main lines at all", spinName(spin))
		}
		t.Logf("modeA %s: reached %d/%d main lines, all pole strengths correct", spinName(spin), reached, len(ref))
	}
}

// TestSolveLowMemModeA_FullExact: run Mode A to the invariant subspace; every root it
// returns must match a dense eigenvalue exactly (no spurious leakage past the ghost filter).
func TestSolveLowMemModeA_FullExact(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping full-subspace low-memory exactness test in -short mode")
	}
	be := backend.Gonum{}
	mx := buildH2O(t, dip.Triplet)
	M := mx.BuildMatrix()
	dense, _ := be.SymEig(M)

	res := SolveLowMem(mx, be, Options{LowMemBlock: 2}) // no MaxBlocks cap → grows out
	var maxErr float64
	for _, r := range res.Values {
		best := math.Inf(1)
		for _, e := range dense {
			if d := math.Abs(r - e); d < best {
				best = d
			}
		}
		if best > maxErr {
			maxErr = best
		}
	}
	if maxErr > 1e-8 {
		t.Errorf("Mode A full-subspace: returned Ritz value off dense by %g", maxErr)
	}
}

func spinName(s dip.Spin) string {
	if s == dip.Triplet {
		return "T"
	}
	return "S"
}

// matchMainLines checks that every clear dense main line is matched by a non-spurious Ritz
// value within tolE (energy) and tolPS (pole strength).
func matchMainLines(t *testing.T, label string, res Result, ref []denseState, tolE, tolPS float64) {
	t.Helper()
	for _, d := range ref {
		best, bestPS, bestErr := 0.0, 0.0, math.Inf(1)
		for k := range res.Values {
			if e := math.Abs(res.Values[k] - d.e); e < bestErr {
				bestErr, best, bestPS = e, res.Values[k], res.PS[k]
			}
		}
		if bestErr > tolE {
			t.Errorf("%s: dense state %.4f Ha (ps %.1f%%) unmatched; nearest Ritz %.4f (Δ=%.2e)",
				label, d.e, d.ps, best, bestErr)
			continue
		}
		if math.Abs(bestPS-d.ps) > tolPS {
			t.Errorf("%s: state %.4f Ha ps mismatch dense=%.2f lowmem=%.2f", label, d.e, d.ps, bestPS)
		}
	}
}

// TestSolveLowMemModeB_SingleBlock pins the degenerate Krylov width: MaxBlocks = 1.
//
// Mode B's banded solver returns only the first and last `band` rows of each eigenvector, with
// band = min(2b-1, dim-1). With two or more accepted blocks band >= last.size and the Ritz
// residual reads its last-block components from the bottom slice. With exactly ONE block the
// dim-1 cap bites — dim == last.size == main — so the bottom slice is one row short and the old
// code indexed it at -1. The mgpu smoke (job 14787917) hit this at -blocks 1; nothing in the
// suite covered it because every other test uses several blocks.
//
// The assertion is deliberately weak on spectroscopy and strong on well-formedness: one block
// cannot converge the spectrum, so this checks the call completes and returns internally
// consistent, finite arrays of the right length.
func TestSolveLowMemModeB_SingleBlock(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping heavy low-memory Lanczos test in -short mode")
	}
	be := backend.Gonum{}
	for _, spin := range []dip.Spin{dip.Singlet, dip.Triplet} {
		for _, nb := range []int{1, 2} {
			mx := buildH2O(t, spin)
			res := SolveLowMem(mx, be, Options{MaxBlocks: nb})

			n := len(res.Values)
			if n == 0 {
				t.Fatalf("spin=%v blocks=%d: no Ritz values returned", spinName(spin), nb)
			}
			if len(res.PS) != n || len(res.Residual) != n {
				t.Fatalf("spin=%v blocks=%d: ragged result: %d values, %d PS, %d residual",
					spinName(spin), nb, n, len(res.PS), len(res.Residual))
			}
			for i := range n {
				if math.IsNaN(res.Values[i]) || math.IsInf(res.Values[i], 0) {
					t.Fatalf("spin=%v blocks=%d: Ritz value %d is %v", spinName(spin), nb, i, res.Values[i])
				}
				if math.IsNaN(res.Residual[i]) || res.Residual[i] < 0 {
					t.Fatalf("spin=%v blocks=%d: residual %d is %v", spinName(spin), nb, i, res.Residual[i])
				}
				if math.IsNaN(res.PS[i]) || res.PS[i] < -1e-9 {
					t.Fatalf("spin=%v blocks=%d: pole strength %d is %v", spinName(spin), nb, i, res.PS[i])
				}
			}
		}
	}
}

// TestEigenAccelReachesADeviceUnderMGPU is the regression guard for a defect that shipped silently:
// under -mgpu the backend is a distributed one, which does not itself implement BandEigKernels, so
// the direct type assertion returned nil and -eig-device was a no-op in the only configuration
// production uses. Nothing failed, nothing was logged — the replay just ran on the host.
//
// The test asserts the resolution rule rather than the outcome, so it works without a GPU: a
// distributed backend must be reachable THROUGH PartitionedDevices, and a backend whose devices
// cannot replay must yield nil rather than a handle that panics when used.
func TestEigenAccelReachesADeviceUnderMGPU(t *testing.T) {
	const n, main = 12, 2 // n > 2*main^2, the distributed shape invariant
	subs := []backend.Backend{backend.Gonum{}, backend.Gonum{}}
	dist, err := backend.NewDistributed(subs, n, main, []int{0, 6, n})
	if err != nil {
		t.Fatalf("NewDistributed: %v", err)
	}

	// The wiring the defect broke: a distributed backend must expose its devices this way.
	pd, ok := dist.(backend.PartitionedDevices)
	if !ok {
		t.Fatal("the distributed backend no longer implements PartitionedDevices, so eigenAccel " +
			"cannot reach a device under -mgpu and -eig-device silently does nothing")
	}
	if pd.NumParts() != len(subs) {
		t.Errorf("NumParts() = %d, want %d", pd.NumParts(), len(subs))
	}

	// Host sub-backends cannot replay, so the answer must be nil — a graceful fallback the caller
	// reports — and NOT a non-nil handle that panics on first use.
	if got := eigenAccel(dist); got != nil {
		t.Errorf("eigenAccel over host sub-backends = %T, want nil", got)
	}
	if got := eigenAccel(backend.Gonum{}); got != nil {
		t.Errorf("eigenAccel(Gonum) = %T, want nil", got)
	}
}

// stripMoments returns the matrices sum_k v[r][k] * theta_k^p * v[r'][k] for p = 0, 1, 2 over a set
// of eigenvector rows. For rows r, r' of the eigenvector matrix of T these are (T^p)[r][r'], so
// they are fixed by the matrix alone: every eigenvector's sign and every choice of basis inside a
// degenerate cluster cancels. That makes them the right way to compare two eigensolvers that
// agree only up to those freedoms.
func stripMoments(theta []float64, rows [][]float64) [3][]float64 {
	n := len(rows)
	var out [3][]float64
	for p := range out {
		out[p] = make([]float64, n*n)
	}
	for a := 0; a < n; a++ {
		for b := 0; b < n; b++ {
			var s [3]float64
			for k, th := range theta {
				x := rows[a][k] * rows[b][k]
				s[0] += x
				s[1] += x * th
				s[2] += x * th * th
			}
			for p := range out {
				out[p][a*n+b] = s[p]
			}
		}
	}
	return out
}

// TestDiagProjectedGemmMatchesChase runs Mode B's projected eigensolve by both routes on random
// block-tridiagonal matrices and requires the same eigenvalues and the same moments of the
// returned eigenvector rows. The shapes cover a sweep that has real work to do after the
// block-tridiagonal reduction, one where that reduction already reaches the target, a single
// block pair, and a target of 1 — where the sweep hands the chase a tridiagonal.
func TestDiagProjectedGemmMatchesChase(t *testing.T) {
	be := backend.Gonum{}
	for _, sh := range []struct{ nb, b, b2 int }{
		{6, 8, 3}, {9, 5, 2}, {4, 12, 12}, {2, 7, 3}, {7, 6, 1}, {12, 4, 3}, {5, 16, 5},
	} {
		t.Run(fmt.Sprintf("blocks=%d/b=%d/b2=%d", sh.nb, sh.b, sh.b2), func(t *testing.T) {
			blocks, _ := buildBlockTri(sh.nb, sh.b, int64(sh.nb*100+sh.b))
			dim := sh.nb * sh.b
			th0, top0, bot0, _, _ := diagProjected(be, blocks, dim, sh.b, sh.b, true, 0, false, 0, nil, nil, false, nil)
			phases := map[string]int{}
			th1, top1, bot1, _, _ := diagProjected(be, blocks, dim, sh.b, sh.b, true, 0, false, sh.b2, nil, nil, true,
				func(name string, _, _ int, _ time.Duration) { phases[name]++ })
			if phases["blockqr"] == 0 || (sh.b2 < sh.b && phases["sbr"] == 0) {
				t.Fatalf("GEMM route did not report its stages: %v", phases)
			}
			scale := 0.0
			for _, v := range th0 {
				scale = math.Max(scale, math.Abs(v))
			}
			for k := range th0 {
				if math.Abs(th0[k]-th1[k]) > 1e-11*scale {
					t.Fatalf("eigenvalue %d: chase %.15g, GEMM %.15g", k, th0[k], th1[k])
				}
			}
			m0 := stripMoments(th0, append(append([][]float64{}, top0...), bot0...))
			m1 := stripMoments(th1, append(append([][]float64{}, top1...), bot1...))
			for p := range m0 {
				tol := 1e-10 * math.Pow(scale, float64(p))
				for i := range m0[p] {
					if math.Abs(m0[p][i]-m1[p][i]) > tol {
						t.Fatalf("moment %d entry %d: chase %.15g, GEMM %.15g", p, i, m0[p][i], m1[p][i])
					}
				}
			}
		})
	}
}

// TestSolveLowMemModeB_GemmMatchesChase is the same comparison through the whole Mode B solve on
// the water DIP matrix, on what a run actually reports: energies and pole strengths.
func TestSolveLowMemModeB_GemmMatchesChase(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping heavy low-memory Lanczos test in -short mode")
	}
	be := backend.Gonum{}
	for _, spin := range []dip.Spin{dip.Singlet, dip.Triplet} {
		mx := buildH2O(t, spin)
		ref := SolveLowMem(mx, be, Options{MaxBlocks: 24})
		got := SolveLowMem(mx, be, Options{MaxBlocks: 24, EigenGemm: true, EigenB2: 4})
		if len(got.Values) != len(ref.Values) {
			t.Fatalf("spin=%s: %d states by the GEMM route, %d by the chase", spinName(spin), len(got.Values), len(ref.Values))
		}
		for k := range ref.Values {
			if math.Abs(got.Values[k]-ref.Values[k]) > 1e-10 || math.Abs(got.PS[k]-ref.PS[k]) > 1e-6 {
				// A pole strength belongs to one eigenvector, so inside a degenerate pair the two
				// routes may split it differently; only the pair's total is defined.
				lo, hi := k, k
				for lo > 0 && math.Abs(ref.Values[lo-1]-ref.Values[k]) < 1e-8 {
					lo--
				}
				for hi+1 < len(ref.Values) && math.Abs(ref.Values[hi+1]-ref.Values[k]) < 1e-8 {
					hi++
				}
				sg, sr := 0.0, 0.0
				for q := lo; q <= hi; q++ {
					sg, sr = sg+got.PS[q], sr+ref.PS[q]
				}
				if math.Abs(got.Values[k]-ref.Values[k]) > 1e-10 || math.Abs(sg-sr) > 1e-6 {
					t.Fatalf("spin=%s state %d: chase E=%.12f PS=%.8f, GEMM E=%.12f PS=%.8f",
						spinName(spin), k, ref.Values[k], ref.PS[k], got.Values[k], got.PS[k])
				}
			}
		}
	}
}

// eigenGemmTiming times the GEMM route on backend be at each shape EIGGEMM_SHAPE="blocks,b,b2[;...]"
// names, stage by stage — e.g. 200,600,32 for the production DIP sector (dim 120000,
// half-bandwidth 1199). EIGGEMM_REF=1 also runs the reference chase, for a direct ratio at a shape
// small enough to afford it.
//
// The matrix is a random block tridiagonal, which is the conservative case for the last stage: a
// real Lanczos matrix deflates heavily in the divide and conquer and a random one barely does.
// There is no reference to compare against at this size — the chase would take the hours this
// route exists to avoid — so the result is checked against the matrix itself: the zeroth and
// first moments of the returned rows must be the identity and the corresponding diagonal block.
func eigenGemmTiming(t *testing.T, gpu backend.Backend, name string) {
	// EIGGEMM_BATCH_MAX overrides sbrBatchMaxElems for the run, which is how the crossover between
	// batched and launch-by-launch products is measured on a given device.
	if v := os.Getenv("EIGGEMM_BATCH_MAX"); v != "" {
		m, err := strconv.Atoi(v)
		if err != nil {
			t.Fatalf("EIGGEMM_BATCH_MAX=%q: %v", v, err)
		}
		defer func(old int) { sbrBatchMaxElems = old }(sbrBatchMaxElems)
		sbrBatchMaxElems = m
		fmt.Fprintf(os.Stderr, "eig-gemm: batching products up to %d elements per member\n", m)
	}
	for _, spec := range strings.Split(os.Getenv("EIGGEMM_SHAPE"), ";") {
		eigenGemmTimingShape(t, gpu, name, spec)
	}
}

func eigenGemmTimingShape(t *testing.T, gpu backend.Backend, name, spec string) {
	var nb, b, b2 int
	if _, err := fmt.Sscanf(spec, "%d,%d,%d", &nb, &b, &b2); err != nil {
		t.Fatalf("EIGGEMM_SHAPE=%q: want blocks,b,b2[;blocks,b,b2...]: %v", spec, err)
	}
	blocks, _ := buildBlockTri(nb, b, 20261127)
	dim := nb * b
	fmt.Fprintf(os.Stderr, "eig-gemm timing on %s: blocks=%d b=%d dim=%d band=%d b2=%d\n", name, nb, b, dim, 2*b-1, b2)
	t0 := time.Now()
	lastChase := time.Duration(0)
	theta, top, bot, _, _ := diagProjected(gpu, blocks, dim, b, b, true, 0, false, b2,
		func(col, cols int, elapsed time.Duration) { lastChase = elapsed }, nil, true,
		func(phase string, done, total int, elapsed time.Duration) {
			if done == total {
				fmt.Fprintf(os.Stderr, "eig-gemm stage %-8s %10.1fs\n", phase, elapsed.Seconds())
			}
		})
	fmt.Fprintf(os.Stderr, "eig-gemm stage %-8s %10.1fs\n", "chase", lastChase.Seconds())
	fmt.Fprintf(os.Stderr, "eig-gemm total          %10.1fs\n", time.Since(t0).Seconds())
	if os.Getenv("EIGGEMM_REF") == "1" {
		t1 := time.Now()
		ref, _, _, _, _ := diagProjected(backend.Gonum{}, blocks, dim, b, b, true, 0, false, 0, nil, nil, false, nil)
		worst := 0.0
		for k := range ref {
			worst = math.Max(worst, math.Abs(ref[k]-theta[k]))
		}
		fmt.Fprintf(os.Stderr, "eig-gemm reference chase %9.1fs, max eigenvalue difference %.3g\n",
			time.Since(t1).Seconds(), worst)
	}

	// A sample of the rows keeps the check to seconds; every 16th still covers both strips.
	var rows [][]float64
	var idx []int // matrix index of each sampled row
	for r := 0; r < b; r += 16 {
		rows, idx = append(rows, top[r]), append(idx, r)
	}
	for r := 0; r < len(bot); r += 16 {
		rows, idx = append(rows, bot[r]), append(idx, dim-len(bot)+r)
	}
	m := stripMoments(theta, rows)
	T := func(i, j int) float64 { // element of the block tridiagonal within one diagonal block
		bi, bj := i/b, j/b
		if bi != bj {
			return 0
		}
		q, p := i%b, j%b
		if p < q {
			q, p = p, q
		}
		return blocks[bi].alpha[q*b+p]
	}
	scale := 0.0
	for _, v := range theta {
		scale = math.Max(scale, math.Abs(v))
	}
	n := len(rows)
	worst0, worst1 := 0.0, 0.0
	for a := 0; a < n; a++ {
		for c := 0; c < n; c++ {
			want0 := 0.0
			if a == c {
				want0 = 1
			}
			worst0 = math.Max(worst0, math.Abs(m[0][a*n+c]-want0))
			worst1 = math.Max(worst1, math.Abs(m[1][a*n+c]-T(idx[a], idx[c])))
		}
	}
	fmt.Fprintf(os.Stderr, "eig-gemm check: |S Sᵀ - I| = %.3g, |S Θ Sᵀ - T| = %.3g (scale %.3g)\n", worst0, worst1, scale)
	// !(ok) rather than bad: math.Max propagates NaN and NaN > tol is false, so the plain form
	// passed a run whose every eigenvalue was NaN (H200 job 16304866, 200,600,32).
	if !(worst0 <= 1e-9) || !(worst1 <= 1e-9*scale) {
		t.Fatalf("GEMM route result fails its moment check at dim %d", dim)
	}
}

// TestEigenGemmTiming is eigenGemmTiming on the host backend. Skipped unless EIGGEMM_SHAPE is set.
func TestEigenGemmTiming(t *testing.T) {
	if os.Getenv("EIGGEMM_SHAPE") == "" {
		t.Skip("EIGGEMM_SHAPE not set")
	}
	eigenGemmTiming(t, backend.Gonum{}, "gonum")
}
