package lanczos

import (
	"math"
	"testing"

	"github.com/leiaSQ/ADCgo/internal/adc/dip"
	"github.com/leiaSQ/goHPC/backend"
	"github.com/leiaSQ/goHPC/photonic"
)

func TestParseQuantSpecInner(t *testing.T) {
	cfg, err := ParseQuantSpec("bits=8,inner=20")
	if err != nil {
		t.Fatalf("bits=8,inner=20: %v", err)
	}
	if cfg.Inner != 20 || cfg.DiagHost {
		t.Fatalf("inner defaults wrong: %+v", cfg)
	}
	cfg, err = ParseQuantSpec("bits=6,noise=1e-2,inner=10,diag=host")
	if err != nil {
		t.Fatalf("diag=host: %v", err)
	}
	if cfg.Inner != 10 || !cfg.DiagHost || cfg.Bits != 6 || cfg.Noise != 1e-2 {
		t.Fatalf("diag=host spec wrong: %+v", cfg)
	}
	if got, want := cfg.String(), "bits=6 noise=0.01 stage=in+out scale=col seed=1 inner=10 diag=host"; got != want {
		t.Errorf("String() = %q, want %q", got, want)
	}
	cfg, err = ParseQuantSpec("unit=backend,inner=12")
	if err != nil {
		t.Fatalf("unit=backend: %v", err)
	}
	if !cfg.Unit || cfg.Bits != 0 || cfg.Inner != 12 || cfg.String() != "unit=backend inner=12" {
		t.Fatalf("unit=backend spec wrong: %+v (%s)", cfg, cfg)
	}
	cfg, err = ParseQuantSpec("bits=8,noise=1e-2,unit=backend,inner=12")
	if err != nil || !cfg.Unit || cfg.Bits != 8 {
		t.Fatalf("model around the backend's unit: %+v, %v", cfg, err)
	}
	// diag= without inner= would be silently ignored by the whole-apply model, and so would
	// noise= without a model to add it.
	for _, bad := range []string{"bits=8,inner=0", "bits=8,inner=-3", "bits=8,inner=x", "bits=8,inner=1001",
		"bits=8,diag=host", "bits=8,diag=unit", "bits=8,inner=5,diag=gpu",
		"inner=5", "unit=backend", "bits=8,unit=backend", "unit=optical,inner=5", "unit=model,inner=5",
		"unit=backend,inner=5,noise=1e-2", "unit=backend,inner=5,diag=host", "bits=8,unit=backend,inner=5,diag=unit"} {
		if _, err := ParseQuantSpec(bad); err == nil {
			t.Errorf("ParseQuantSpec(%q) = nil error, want a rejection", bad)
		}
	}
}

// TestMixedPrecisionDavidsonMatchesDense is the gate for the claim mixedprec.go makes: with
// the correction solves on a reduced-precision unit — down to 4 effective bits, with
// readout noise — the driver still converges to the dense eigenvalues at a tight residual,
// because the Rayleigh-Ritz images and the residual never leave float64.
func TestMixedPrecisionDavidsonMatchesDense(t *testing.T) {
	be := backend.Gonum{}
	const nr = 6
	const tolE, tolPS = 1e-7, 1.0
	cfgs := []string{
		"bits=52,inner=8",
		"bits=8,inner=8",
		"bits=8,inner=8,diag=host",
		"bits=8,noise=1e-2,inner=8",
		"bits=4,noise=3e-2,inner=8,diag=host",
		"bits=8,inner=8,scale=panel",
		"bits=8,inner=3,stage=out",
	}
	for _, spin := range []dip.Spin{dip.Singlet, dip.Triplet} {
		ref := SolveDense(buildH2O(t, spin), be)
		for _, spec := range cfgs {
			cfg, err := ParseQuantSpec(spec)
			if err != nil {
				t.Fatalf("%s: %v", spec, err)
			}
			// maxsp 4*nr exercises the restart taken ahead of a unit solve; 0 grows freely.
			for _, maxsp := range []int{4 * nr, 0} {
				mx := buildH2O(t, spin)
				res := SolveDavidson(mx, be, Options{NRoots: nr, ConvThr: 1e-9, MaxDim: maxsp, MaxIters: 1000, InnerQuant: &cfg})
				if len(res.Values) != nr {
					t.Fatalf("spin %d %s maxsp %d: got %d roots, want %d", spin, spec, maxsp, len(res.Values), nr)
				}
				for k := range nr {
					if e := math.Abs(res.Values[k] - ref.Values[k]); e > tolE {
						t.Errorf("spin %d %s maxsp %d root %d: mixed %.10f dense %.10f Δ=%.2e",
							spin, spec, maxsp, k, res.Values[k], ref.Values[k], e)
					}
					if p := math.Abs(res.PS[k] - ref.PS[k]); p > tolPS {
						t.Errorf("spin %d %s maxsp %d root %d PS: mixed %.4f dense %.4f",
							spin, spec, maxsp, k, res.PS[k], ref.PS[k])
					}
					if res.Residual[k] > 1e-8 {
						t.Errorf("spin %d %s maxsp %d root %d: residual %.2e exceeds threshold",
							spin, spec, maxsp, k, res.Residual[k])
					}
				}
				if res.Inner.Calls == 0 || res.Inner.Cols < res.Inner.Calls || res.Inner.Solves == 0 {
					t.Errorf("spin %d %s maxsp %d: unit did no work: %+v", spin, spec, maxsp, res.Inner)
				}
				if res.Iters == 0 || res.ApplyCols == 0 {
					t.Errorf("spin %d %s maxsp %d: outer counters empty: iters %d cols %d", spin, spec, maxsp, res.Iters, res.ApplyCols)
				}
				t.Logf("spin %d %-38s maxsp %2d: outer %3d  float64 cols %4d  unit cols %5d in %4d calls  solves %3d  fallback %3d",
					spin, spec, maxsp, res.Iters, res.ApplyCols, res.Inner.Cols, res.Inner.Calls, res.Inner.Solves, res.Inner.Fallback)
			}
		}
		for _, maxsp := range []int{4 * nr, 0} {
			res := SolveDavidson(buildH2O(t, spin), be, Options{NRoots: nr, ConvThr: 1e-9, MaxDim: maxsp, MaxIters: 1000})
			t.Logf("spin %d %-38s maxsp %2d: outer %3d  float64 cols %4d", spin, "davidson-liu", maxsp, res.Iters, res.ApplyCols)
			if res.Inner != (InnerStats{}) {
				t.Errorf("spin %d maxsp %d: plain Davidson reports unit work: %+v", spin, maxsp, res.Inner)
			}
		}
	}
}

// TestMixedPrecisionNoiseReproducible: a noisy unit is seeded per (apply, column), so two
// identical solves agree bit for bit.
func TestMixedPrecisionNoiseReproducible(t *testing.T) {
	be := backend.Gonum{}
	cfg, err := ParseQuantSpec("bits=6,noise=1e-2,inner=6,seed=5")
	if err != nil {
		t.Fatal(err)
	}
	solve := func() Result {
		return SolveDavidson(buildH2O(t, dip.Singlet), be, Options{NRoots: 4, ConvThr: 1e-8, MaxIters: 500, InnerQuant: &cfg})
	}
	a, b := solve(), solve()
	if a.Iters != b.Iters || a.ApplyCols != b.ApplyCols || a.Inner != b.Inner {
		t.Fatalf("counters differ between identical runs: %d/%d/%+v vs %d/%d/%+v", a.Iters, a.ApplyCols, a.Inner, b.Iters, b.ApplyCols, b.Inner)
	}
	for k := range a.Values {
		if a.Values[k] != b.Values[k] || a.Residual[k] != b.Residual[k] {
			t.Errorf("root %d differs between identical runs: %.17g vs %.17g", k, a.Values[k], b.Values[k])
		}
	}
}

// TestMixedPrecisionOnBackendUnit: the same gate with the correction solves on a backend's
// own unit — goHPC's bfloat16 software unit, the number format of an optical processor's
// programming interface — instead of on the model. One operator, built once on that
// backend, serves the float64 applies and the unit's; the solve must leave the backend
// exact, and a backend without a unit must be refused, not run in float64.
func TestMixedPrecisionOnBackendUnit(t *testing.T) {
	const nr = 6
	for _, spec := range []string{"unit=backend,inner=8", "bits=8,noise=1e-2,unit=backend,inner=8"} {
		cfg, err := ParseQuantSpec(spec)
		if err != nil {
			t.Fatalf("%s: %v", spec, err)
		}
		for _, spin := range []dip.Spin{dip.Singlet, dip.Triplet} {
			ref := SolveDense(buildH2O(t, spin), backend.Gonum{})
			be := photonic.New(photonic.Soft{})
			res := SolveDavidson(buildH2OWith(t, spin, be), be, Options{NRoots: nr, ConvThr: 1e-9, MaxIters: 1000, InnerQuant: &cfg})
			if len(res.Values) != nr {
				t.Fatalf("%s spin %d: got %d roots, want %d", spec, spin, len(res.Values), nr)
			}
			for k := range nr {
				if e := math.Abs(res.Values[k] - ref.Values[k]); e > 1e-7 {
					t.Errorf("%s spin %d root %d: unit %.10f dense %.10f Δ=%.2e", spec, spin, k, res.Values[k], ref.Values[k], e)
				}
				if res.Residual[k] > 1e-8 {
					t.Errorf("%s spin %d root %d: residual %.2e exceeds threshold", spec, spin, k, res.Residual[k])
				}
			}
			st := be.UnitStats()
			if st.Products == 0 || res.Inner.Calls == 0 {
				t.Errorf("%s spin %d: the unit did no work: %+v, %+v", spec, spin, st, res.Inner)
			}
			if be.Reduced(false) {
				t.Errorf("%s spin %d: the solve left the backend on its unit", spec, spin)
			}
			t.Logf("%-40s spin %d: outer %3d  float64 cols %4d  unit cols %5d in %4d calls (%d block products)  fallback %3d",
				spec, spin, res.Iters, res.ApplyCols, res.Inner.Cols, res.Inner.Calls, st.Products, res.Inner.Fallback)
		}
	}

	cfg, _ := ParseQuantSpec("unit=backend,inner=8")
	defer func() {
		if recover() == nil {
			t.Error("unit=backend on a backend without a unit was accepted")
		}
	}()
	SolveDavidson(buildH2O(t, dip.Singlet), backend.Gonum{}, Options{NRoots: 2, InnerQuant: &cfg})
}
