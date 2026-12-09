package classify

import (
	"math"
	"testing"

	"github.com/leiaSQ/ADCgo/internal/adcanalysis/model"
)

// h2oGroups mirrors the &popana grouping of the H2O test data, with each atom
// column as its own site (the identity grouping).
var h2oGroups = []model.Site{
	{Name: "O"}, {Name: "H1"}, {Name: "H2"},
}

// firstStateRow is the popana row of the 39.6604 eV state in adcdip1.out:
//
//	O      O/H1    O/H2    H1      H1/H2   H2
//	0.8065 0.0131  0.0131  0.0004  0.0002  0.0004
func firstStateRow() model.PopRow {
	return model.PopRow{
		EnergyEV: 39.6604,
		OneSite:  map[string]float64{"O": 0.8065, "H1": 0.0004, "H2": 0.0004},
		TwoSite:  map[string]float64{"O/H1": 0.0131, "O/H2": 0.0131, "H1/H2": 0.0002},
	}
}

const eps = 1e-9

func weightOf(chs []model.Channel, name string) (float64, bool) {
	for _, c := range chs {
		if c.Name == name {
			return c.Weight, true
		}
	}
	return 0, false
}

func TestClassifyRoutesPopulation(t *testing.T) {
	chs := Classify("O", h2oGroups, firstStateRow(), DefaultOptions())

	want := map[string]float64{
		"Meitner-Auger@O": 0.8065,
		"ICD:O->H1":       0.0131,
		"ICD:O->H2":       0.0131,
		"ETMD(2):O->H1":   0.0004, // H1 one-site: both holes on that neighbour
		"ETMD(2):O->H2":   0.0004,
		"ETMD(3)@O":       0.0002, // H1/H2 two-site: holes on two neighbours
	}
	if len(chs) != len(want) {
		t.Fatalf("got %d channels %+v, want %d", len(chs), chs, len(want))
	}
	for name, w := range want {
		got, ok := weightOf(chs, name)
		if !ok {
			t.Errorf("channel %q missing", name)
			continue
		}
		if math.Abs(got-w) > eps {
			t.Errorf("channel %q weight = %.6f, want %.6f", name, got, w)
		}
	}
}

// The sum of all channel weights must equal the row's total two-hole
// population: classification routes, it never creates or destroys weight.
func TestClassifyConservesWeight(t *testing.T) {
	row := firstStateRow()
	chs := Classify("O", h2oGroups, row, Options{IncludeZero: true})
	var sum float64
	for _, c := range chs {
		sum += c.Weight
	}
	if d := math.Abs(sum - row.Sum()); d > eps {
		t.Errorf("channel weights sum to %.6f, row total %.6f (|Δ|=%.2e)", sum, row.Sum(), d)
	}
}

// Canonical order: Meitner-Auger@A first, ICDs in site order, then ETMD(2) in
// site order, then ETMD(3).
func TestClassifyCanonicalOrder(t *testing.T) {
	chs := Classify("O", h2oGroups, firstStateRow(), Options{IncludeZero: true})
	wantOrder := []string{"Meitner-Auger@O", "ICD:O->H1", "ICD:O->H2",
		"ETMD(2):O->H1", "ETMD(2):O->H2", "ETMD(3)@O"}
	if len(chs) != len(wantOrder) {
		t.Fatalf("got %d channels, want %d: %+v", len(chs), len(wantOrder), chs)
	}
	for i, name := range wantOrder {
		if chs[i].Name != name {
			t.Errorf("channel[%d] = %q, want %q", i, chs[i].Name, name)
		}
	}
}

// A different initial atom re-routes the same row: H1-initiated decay turns the
// O/H1 weight into ICD:H1->O and the O one-site weight into ETMD(2):H1->O.
func TestClassifyDifferentInitialAtom(t *testing.T) {
	chs := Classify("H1", h2oGroups, firstStateRow(), DefaultOptions())

	if w, ok := weightOf(chs, "Meitner-Auger@H1"); !ok || math.Abs(w-0.0004) > eps {
		t.Errorf("Meitner-Auger@H1 = %.6f (ok=%v), want 0.0004", w, ok)
	}
	if w, ok := weightOf(chs, "ICD:H1->O"); !ok || math.Abs(w-0.0131) > eps {
		t.Errorf("ICD:H1->O = %.6f (ok=%v), want 0.0131", w, ok)
	}
	if w, ok := weightOf(chs, "ICD:H1->H2"); !ok || math.Abs(w-0.0002) > eps {
		t.Errorf("ICD:H1->H2 = %.6f (ok=%v), want 0.0002", w, ok)
	}
	// ETMD(2):H1->B = B one-site, per neighbour B (both holes on one non-H1 site).
	if w, ok := weightOf(chs, "ETMD(2):H1->O"); !ok || math.Abs(w-0.8065) > eps {
		t.Errorf("ETMD(2):H1->O = %.6f (ok=%v), want 0.8065", w, ok)
	}
	if w, ok := weightOf(chs, "ETMD(2):H1->H2"); !ok || math.Abs(w-0.0004) > eps {
		t.Errorf("ETMD(2):H1->H2 = %.6f (ok=%v), want 0.0004", w, ok)
	}
	// ETMD(3)@H1 = O/H2 two-site (holes on two non-H1 sites).
	if w, ok := weightOf(chs, "ETMD(3)@H1"); !ok || math.Abs(w-0.0131) > eps {
		t.Errorf("ETMD(3)@H1 = %.6f (ok=%v), want 0.0131", w, ok)
	}
}

// MinWeight drops small channels; the surviving set is exactly those above it.
func TestClassifyMinWeight(t *testing.T) {
	chs := Classify("O", h2oGroups, firstStateRow(), Options{MinWeight: 0.01})
	for _, c := range chs {
		if c.Weight <= 0.01 {
			t.Errorf("channel %q weight %.6f survived MinWeight=0.01", c.Name, c.Weight)
		}
	}
	// Meitner-Auger and the two ICDs clear 0.01; the ETMD(2) (0.0004 each) and
	// ETMD(3) (0.0002) channels do not.
	for _, name := range []string{"ETMD(2):O->H1", "ETMD(2):O->H2", "ETMD(3)@O"} {
		if _, ok := weightOf(chs, name); ok {
			t.Errorf("%s should have been dropped by MinWeight", name)
		}
	}
	if len(chs) != 3 {
		t.Errorf("got %d channels, want 3: %+v", len(chs), chs)
	}
}

// MinFraction is relative to the row total (~0.8337 here). 0.5 keeps only
// Meitner-Auger@O (0.8065/0.8337 ~= 0.967).
func TestClassifyMinFraction(t *testing.T) {
	chs := Classify("O", h2oGroups, firstStateRow(), Options{MinFraction: 0.5})
	if len(chs) != 1 || chs[0].Name != "Meitner-Auger@O" {
		t.Fatalf("MinFraction=0.5 gave %+v, want only Meitner-Auger@O", chs)
	}
}

// IncludeZero pads the canonical set even where weights are zero/negative.
func TestClassifyIncludeZero(t *testing.T) {
	row := model.PopRow{
		EnergyEV: 58.8850,
		OneSite:  map[string]float64{"O": 0.5624, "H1": -0.0000, "H2": -0.0000},
		TwoSite:  map[string]float64{"O/H1": 0.1179, "O/H2": 0.1179, "H1/H2": -0.0000},
	}
	chs := Classify("O", h2oGroups, row, Options{IncludeZero: true})
	if len(chs) != 6 {
		t.Fatalf("IncludeZero gave %d channels, want 6: %+v", len(chs), chs)
	}
	// Without IncludeZero, the negative-rounding ETMD buckets disappear.
	bare := Classify("O", h2oGroups, row, DefaultOptions())
	for _, name := range []string{"ETMD(2):O->H1", "ETMD(2):O->H2", "ETMD(3)@O"} {
		if _, ok := weightOf(bare, name); ok {
			t.Errorf("%s (negative-rounding) should be dropped by default", name)
		}
	}
}

func TestValidateInitialAtom(t *testing.T) {
	if err := ValidateInitialAtom("O", h2oGroups); err != nil {
		t.Errorf("O should be valid: %v", err)
	}
	if err := ValidateInitialAtom("N", h2oGroups); err == nil {
		t.Errorf("N should be rejected")
	}
}

// hSite groups H1 and H2 into a single "H" decay unit.
var hSite = []model.Site{
	{Name: "O", Members: []string{"O"}},
	{Name: "H", Members: []string{"H1", "H2"}},
}

// Regroup folds intra-site two-hole weight into the site's one-site bucket and
// merges parallel two-site entries, conserving the total population.
func TestRegroupFoldsIntraSitePairs(t *testing.T) {
	got := Regroup(firstStateRow(), hSite)

	if w := got.OneSite["O"]; math.Abs(w-0.8065) > eps {
		t.Errorf("O one-site = %.6f, want 0.8065", w)
	}
	// H one-site = H1 + H2 one-site + the folded H1/H2 two-site weight.
	if w := got.OneSite["H"]; math.Abs(w-(0.0004+0.0004+0.0002)) > eps {
		t.Errorf("H one-site = %.6f, want 0.0010", w)
	}
	// O/H1 and O/H2 collapse into a single O/H two-site entry.
	if w := got.TwoSite["O/H"]; math.Abs(w-(0.0131+0.0131)) > eps {
		t.Errorf("O/H two-site = %.6f, want 0.0262", w)
	}
	if len(got.TwoSite) != 1 {
		t.Errorf("got %d two-site entries, want 1: %+v", len(got.TwoSite), got.TwoSite)
	}
	if d := math.Abs(got.Sum() - firstStateRow().Sum()); d > eps {
		t.Errorf("regroup changed total: %.6f vs %.6f", got.Sum(), firstStateRow().Sum())
	}
}

// Grouping reclassifies ETMD: with H1,H2 as one site, O-initiated decay sees the
// former H1/H2 weight as ETMD(2):O->H (both holes on the H unit), not ETMD(3).
func TestClassifyETMDWithGrouping(t *testing.T) {
	row := Regroup(firstStateRow(), hSite)
	chs := Classify("O", hSite, row, Options{IncludeZero: true})

	if w, ok := weightOf(chs, "ETMD(2):O->H"); !ok || math.Abs(w-(0.0004+0.0004+0.0002)) > eps {
		t.Errorf("ETMD(2):O->H = %.6f (ok=%v), want 0.0010", w, ok)
	}
	// With O and H the only sites, there is no second neighbour for the two
	// holes to split across, so ETMD(3) is not a possible channel and is not
	// emitted at all — even with IncludeZero.
	if w, ok := weightOf(chs, "ETMD(3)@O"); ok {
		t.Errorf("ETMD(3)@O should be absent with only one neighbour site, got %.6f", w)
	}
	if w, ok := weightOf(chs, "ICD:O->H"); !ok || math.Abs(w-0.0262) > eps {
		t.Errorf("ICD:O->H = %.6f (ok=%v), want 0.0262", w, ok)
	}
}

// With every column folded into one site, that site is the only place the two
// holes can sit, so the sole possible channel is local Meitner-Auger. ICD and both ETMD
// channels need a neighbour site and must not appear — not even at zero weight
// with IncludeZero. (Regression: a single group used to still advertise
// ETMD(2)/ETMD(3).)
func TestClassifySingleSiteOnlyMeitnerAuger(t *testing.T) {
	water := []model.Site{{Name: "water", Members: []string{"O", "H1", "H2"}}}
	row := Regroup(firstStateRow(), water)
	chs := Classify("water", water, row, Options{IncludeZero: true})

	if len(chs) != 1 {
		t.Fatalf("got %d channels %+v, want exactly Meitner-Auger@water", len(chs), chs)
	}
	if w, ok := weightOf(chs, "Meitner-Auger@water"); !ok || math.Abs(w-firstStateRow().Sum()) > eps {
		t.Errorf("Meitner-Auger@water = %.6f (ok=%v), want all weight %.6f", w, ok, firstStateRow().Sum())
	}
}

// Discount drops a passive column's own one-site weight, halves a two-site weight
// that straddles an active and a passive column (crediting only the active hole),
// and removes a two-site weight whose both columns are passive — leaving an
// active-only one-site weight untouched.
func TestDiscountHalvesPassivePairs(t *testing.T) {
	passive := map[string]bool{"H1": true, "H2": true}
	got := Discount(firstStateRow(), passive)

	wantOne := map[string]float64{"O": 0.8065}                            // H1, H2 one-site dropped
	wantTwo := map[string]float64{"O/H1": 0.0131 / 2, "O/H2": 0.0131 / 2} // H1/H2 dropped
	if len(got.OneSite) != len(wantOne) || len(got.TwoSite) != len(wantTwo) {
		t.Fatalf("got one=%v two=%v, want one=%v two=%v", got.OneSite, got.TwoSite, wantOne, wantTwo)
	}
	for k, w := range wantOne {
		if math.Abs(got.OneSite[k]-w) > eps {
			t.Errorf("OneSite[%q] = %.6f, want %.6f", k, got.OneSite[k], w)
		}
	}
	for k, w := range wantTwo {
		if math.Abs(got.TwoSite[k]-w) > eps {
			t.Errorf("TwoSite[%q] = %.6f, want %.6f", k, got.TwoSite[k], w)
		}
	}
}

// Discount with no passive columns is the identity: every weight is preserved.
func TestDiscountNoPassiveIsIdentity(t *testing.T) {
	row := firstStateRow()
	got := Discount(row, PassiveSet([]model.Site{{Name: "O"}, {Name: "H1"}, {Name: "H2"}}))
	if math.Abs(got.Sum()-row.Sum()) > eps {
		t.Errorf("discounted total %.6f, want unchanged %.6f", got.Sum(), row.Sum())
	}
}

// End to end for the motivating case: a water site whose hydrogens are passive.
// Meitner-Auger@water credits the O one-site weight in full and the two O/H pairs at half
// (one hole still on O), and discards the all-hydrogen H1, H2, H1/H2 weight.
func TestPassiveWaterDiscountsHydrogens(t *testing.T) {
	water := []model.Site{{
		Name:    "water",
		Members: []string{"O", "H1", "H2"},
		Passive: []string{"H1", "H2"},
	}}
	row := Regroup(Discount(firstStateRow(), PassiveSet(water)), water)
	chs := Classify("water", water, row, Options{IncludeZero: true})

	want := 0.8065 + 0.0131/2 + 0.0131/2 // O full + two O/H halves
	if len(chs) != 1 {
		t.Fatalf("got %d channels %+v, want exactly Meitner-Auger@water", len(chs), chs)
	}
	if w, ok := weightOf(chs, "Meitner-Auger@water"); !ok || math.Abs(w-want) > eps {
		t.Errorf("Meitner-Auger@water = %.6f (ok=%v), want %.6f", w, ok, want)
	}
}

// dimerSites is a two-fragment system with each fragment one site.
var dimerSites = []model.Site{{Name: "A"}, {Name: "B"}}

// dimerRow puts weight in every slot of a two-site system: both holes on A, both
// on B, and one on each.
func dimerRow() model.PopRow {
	return model.PopRow{
		OneSite: map[string]float64{"A": 0.30, "B": 0.20},
		TwoSite: map[string]float64{"A/B": 0.50},
	}
}

// Both initial sites give both directions of ICD and ETMD(2), each at half
// weight, and the state's total is unchanged.
func TestClassifyAllBothDirections(t *testing.T) {
	chs := ClassifyAll([]string{"A", "B"}, dimerSites, dimerRow(), DefaultOptions())
	want := map[string]float64{
		"Meitner-Auger@A": 0.15, // A one-site, vacancy on A
		"Meitner-Auger@B": 0.10, // B one-site, vacancy on B
		"ICD:A->B":        0.25,
		"ICD:B->A":        0.25,
		"ETMD(2):A->B":    0.10, // B one-site, vacancy on A
		"ETMD(2):B->A":    0.15, // A one-site, vacancy on B
	}
	if len(chs) != len(want) {
		t.Fatalf("got %d channels %+v, want %d", len(chs), chs, len(want))
	}
	var sum float64
	for _, c := range chs {
		sum += c.Weight
		w, ok := want[c.Name]
		if !ok {
			t.Errorf("unexpected channel %q", c.Name)
			continue
		}
		if math.Abs(c.Weight-w) > eps {
			t.Errorf("%s = %.6f, want %.6f", c.Name, c.Weight, w)
		}
	}
	if d := math.Abs(sum - dimerRow().Sum()); d > eps {
		t.Errorf("weights sum to %.6f, row total %.6f", sum, dimerRow().Sum())
	}
}

// One initial site is exactly Classify: no share is applied.
func TestClassifyAllSingleSiteIsClassify(t *testing.T) {
	got := ClassifyAll([]string{"O"}, h2oGroups, firstStateRow(), DefaultOptions())
	want := Classify("O", h2oGroups, firstStateRow(), DefaultOptions())
	if len(got) != len(want) {
		t.Fatalf("got %d channels, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("channel[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
}

func TestResolveInitialSites(t *testing.T) {
	for _, tc := range []struct {
		spec string
		want []string
	}{
		{"O", []string{"O"}},
		{"O,H1", []string{"O", "H1"}},
		{" H2 , O ,H2", []string{"H2", "O"}},
		{"all", []string{"O", "H1", "H2"}},
		{"ALL", []string{"O", "H1", "H2"}},
	} {
		got, err := ResolveInitialSites(tc.spec, h2oGroups)
		if err != nil {
			t.Errorf("%q: %v", tc.spec, err)
			continue
		}
		if len(got) != len(tc.want) {
			t.Errorf("%q = %v, want %v", tc.spec, got, tc.want)
			continue
		}
		for i := range got {
			if got[i] != tc.want[i] {
				t.Errorf("%q = %v, want %v", tc.spec, got, tc.want)
				break
			}
		}
	}
	for _, bad := range []string{"", " , ", "N", "O,N"} {
		if _, err := ResolveInitialSites(bad, h2oGroups); err == nil {
			t.Errorf("%q should be rejected", bad)
		}
	}
}

// The canonical list is family-major: every Meitner-Auger, then every ICD, then
// every ETMD(2), then ETMD(3), and it names exactly what ClassifyAll can emit.
func TestCanonicalChannelsFamilyMajor(t *testing.T) {
	got := CanonicalChannels([]string{"A", "B"}, dimerSites)
	want := []string{"Meitner-Auger@A", "Meitner-Auger@B", "ICD:A->B", "ICD:B->A",
		"ETMD(2):A->B", "ETMD(2):B->A"}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("channel[%d] = %q, want %q", i, got[i], want[i])
		}
	}
	canon := make(map[string]bool, len(got))
	for _, c := range got {
		canon[c] = true
	}
	for _, c := range ClassifyAll([]string{"A", "B"}, dimerSites, dimerRow(), Options{IncludeZero: true}) {
		if !canon[c.Name] {
			t.Errorf("ClassifyAll emitted %q, not in CanonicalChannels", c.Name)
		}
	}
	h2o := CanonicalChannels([]string{"O"}, h2oGroups)
	if last := h2o[len(h2o)-1]; last != "ETMD(3)@O" {
		t.Errorf("h2o canonical ends in %q, want ETMD(3)@O", last)
	}
}
