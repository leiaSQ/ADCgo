package spectrum

import (
	"math"
	"testing"

	"github.com/leiaSQ/ADCgo/internal/adc/analyze"
	"github.com/leiaSQ/ADCgo/internal/adc/mo"
	"github.com/leiaSQ/goHPC/backend"
)

func groups() []Site {
	return []Site{{Name: "O"}, {Name: "H1"}, {Name: "H2"}}
}

// oneSector builds a minimal DIP sector with a single state carrying the
// 39.66 eV population row from the h2o DIP reference.
func oneSector() analyze.Sector {
	pop := &analyze.Pop{
		OneSite: map[string]float64{"O": 0.8065, "H1": 0.0004, "H2": 0.0004},
		TwoSite: map[string]float64{"O/H1": 0.0131, "O/H2": 0.0131, "H1/H2": 0.0002},
	}
	return analyze.Sector{
		Irrep: 1, Spin: 1,
		States: []analyze.State{{
			Index: 1, EnergyEV: 39.660357, PSPercent: 83.39, Pop: pop,
		}},
	}
}

func TestBuildDIPFlattensStateIntoLines(t *testing.T) {
	spec, skipped, err := BuildDIP([]analyze.Sector{oneSector()}, groups(), DIPOptions{
		InitialAtom:         "O",
		Classify:            DefaultOptions(),
		SingletTripletRatio: 3.0,
		SourceFiles:         []string{"h2o.fcidump"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if skipped != 0 {
		t.Errorf("skipped = %d, want 0", skipped)
	}

	// One line per surviving channel: Meitner-Auger@O, two ICDs, two ETMD(2), ETMD(3).
	if len(spec.Lines) != 6 {
		t.Fatalf("got %d lines, want 6: %+v", len(spec.Lines), spec.Lines)
	}
	if got := spec.Channels; len(got) != 6 || got[0] != "Meitner-Auger@O" || got[5] != "ETMD(3)@O" {
		t.Errorf("canonical channels = %v", got)
	}
	for _, l := range spec.Lines {
		if l.Energy != 39.660357 || l.Spin != 1 || l.Irrep != 1 || l.StateRef != "irrep1/s1/#1" {
			t.Errorf("line carries wrong state fields: %+v", l)
		}
	}
	if spec.Meta.Kind != "dip" || spec.Meta.EnergyUnit != "eV" || spec.Meta.SingletTripletRatio != 3.0 {
		t.Errorf("meta = %+v", spec.Meta)
	}
	if len(spec.Meta.Irreps) != 1 || spec.Meta.Irreps[0] != "1" {
		t.Errorf("irreps = %v, want [1]", spec.Meta.Irreps)
	}
}

// Intensities must sum to the row total: spectrum building only flattens, it
// does not pre-weight by the singlet:triplet ratio.
func TestBuildDIPConservesIntensity(t *testing.T) {
	spec, _, err := BuildDIP([]analyze.Sector{oneSector()}, groups(), DIPOptions{
		InitialAtom: "O",
		Classify:    Options{IncludeZero: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, l := range spec.Lines {
		sum += l.Intensity
	}
	if d := math.Abs(sum - 0.8337); d > 1e-9 {
		t.Errorf("intensity sum = %.6f, want 0.8337 (|Δ|=%.2e)", sum, d)
	}
}

func TestBuildDIPSkipsStatesWithoutPop(t *testing.T) {
	sec := oneSector()
	sec.States = append(sec.States, analyze.State{Index: 2, EnergyEV: 50, Pop: nil})
	spec, skipped, err := BuildDIP([]analyze.Sector{sec}, groups(), DIPOptions{
		InitialAtom: "O", Classify: DefaultOptions(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if skipped != 1 {
		t.Errorf("skipped = %d, want 1", skipped)
	}
	for _, l := range spec.Lines {
		if l.StateRef == "irrep1/s1/#2" {
			t.Errorf("pop-less state leaked a line: %+v", l)
		}
	}
}

func TestBuildDIPRejectsUnknownAtom(t *testing.T) {
	if _, _, err := BuildDIP([]analyze.Sector{oneSector()}, groups(), DIPOptions{InitialAtom: "N"}); err == nil {
		t.Error("expected error for unknown initial atom")
	}
}

// BuildSIP flattens per orbital; intensities are Coeff² and recover ps/100.
func TestBuildSIPPerOrbital(t *testing.T) {
	secs := []analyze.SIPSector{{
		Irrep: 1, Spin: 2,
		States: []analyze.SIPState{{
			Index: 1, EnergyEV: 12.5, PSPercent: 91.0,
			Main: []analyze.OrbWeight{{Orbital: 3, Coeff: 0.9}, {Orbital: 5, Coeff: -0.3}},
		}},
	}}
	orbSym := []int{0, 0, 1, 0, 3} // MO 3 -> sym 1, MO 5 -> sym 3
	spec, err := BuildSIP(secs, orbSym, SIPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if spec.Meta.Kind != "sip" {
		t.Errorf("kind = %q, want sip", spec.Meta.Kind)
	}
	if len(spec.Lines) != 2 {
		t.Fatalf("got %d lines, want 2: %+v", len(spec.Lines), spec.Lines)
	}
	byChan := map[string]float64{}
	for _, l := range spec.Lines {
		byChan[l.Channel] = l.Intensity
		if l.Energy != 12.5 || l.Spin != 2 || l.StateRef != "irrep1/s2/#1" {
			t.Errorf("line fields wrong: %+v", l)
		}
	}
	if d := math.Abs(byChan["MO 3 (sym 1)"] - 0.81); d > 1e-9 {
		t.Errorf("MO 3 intensity = %.6f, want 0.81", byChan["MO 3 (sym 1)"])
	}
	if d := math.Abs(byChan["MO 5 (sym 3)"] - 0.09); d > 1e-9 {
		t.Errorf("MO 5 intensity = %.6f, want 0.09", byChan["MO 5 (sym 3)"])
	}
	if got := spec.Channels; len(got) != 2 || got[0] != "MO 3 (sym 1)" || got[1] != "MO 5 (sym 3)" {
		t.Errorf("channels = %v", got)
	}
}

func TestBuildSIPRejectsEmpty(t *testing.T) {
	if _, err := BuildSIP(nil, nil, SIPOptions{}); err == nil {
		t.Error("expected error for no states")
	}
}

// BuildBareDIP flattens every state onto one "states" channel with no MO sidecar,
// intensity = ps/100.
func TestBuildBareDIP(t *testing.T) {
	secs := []analyze.Sector{{
		Irrep: 1, Spin: 1,
		States: []analyze.State{
			{Index: 1, EnergyEV: 39.66, PSPercent: 83.39},
			{Index: 2, EnergyEV: 41.20, PSPercent: 50.0},
		},
	}}
	spec := BuildBareDIP(secs, BareOptions{})

	if spec.Meta.Kind != "dip" || spec.Meta.EnergyUnit != "eV" {
		t.Errorf("meta = %+v", spec.Meta)
	}
	if got := spec.Channels; len(got) != 1 || got[0] != bareChannel {
		t.Errorf("channels = %v, want [%q]", got, bareChannel)
	}
	if len(spec.Lines) != 2 {
		t.Fatalf("got %d lines, want 2: %+v", len(spec.Lines), spec.Lines)
	}
	l0 := spec.Lines[0]
	if l0.Energy != 39.66 || l0.Channel != bareChannel || l0.Spin != 1 || l0.Irrep != 1 ||
		l0.StateRef != "irrep1/s1/#1" || l0.PSPercent != 83.39 {
		t.Errorf("line 0 fields wrong: %+v", l0)
	}
	if d := math.Abs(l0.Intensity - 0.8339); d > 1e-9 {
		t.Errorf("line 0 intensity = %.6f, want ps/100 = 0.8339", l0.Intensity)
	}
	if d := math.Abs(spec.Lines[1].Intensity - 0.5); d > 1e-9 {
		t.Errorf("line 1 intensity = %.6f, want 0.5", spec.Lines[1].Intensity)
	}
}

// BuildBareSIP is the single-ionization counterpart: one line per state, not per
// orbital, on the single "states" channel.
func TestBuildBareSIP(t *testing.T) {
	secs := []analyze.SIPSector{{
		Irrep: 2, Spin: 2,
		States: []analyze.SIPState{{
			Index: 1, EnergyEV: 12.5, PSPercent: 91.0,
			Main: []analyze.OrbWeight{{Orbital: 3, Coeff: 0.9}, {Orbital: 5, Coeff: -0.3}},
		}},
	}}
	spec := BuildBareSIP(secs, BareOptions{})

	if spec.Meta.Kind != "sip" {
		t.Errorf("kind = %q, want sip", spec.Meta.Kind)
	}
	if got := spec.Channels; len(got) != 1 || got[0] != bareChannel {
		t.Errorf("channels = %v, want [%q]", got, bareChannel)
	}
	if len(spec.Lines) != 1 {
		t.Fatalf("got %d lines, want 1 (per-state, not per-orbital): %+v", len(spec.Lines), spec.Lines)
	}
	l := spec.Lines[0]
	if l.Energy != 12.5 || l.Channel != bareChannel || l.Spin != 2 || l.StateRef != "irrep2/s2/#1" {
		t.Errorf("line fields wrong: %+v", l)
	}
	if d := math.Abs(l.Intensity - 0.91); d > 1e-9 {
		t.Errorf("intensity = %.6f, want ps/100 = 0.91", l.Intensity)
	}
}

// dimerSites is a two-fragment system, each fragment one site.
var dimerSites = []Site{{Name: "A"}, {Name: "B"}}

// FinalHoles splits a state by where its holes sit, with no initial site: the
// weights are the row's own and carry their sites.
func TestFinalHolesSplitsByHoleSites(t *testing.T) {
	row := Row{
		OneSite: map[string]float64{"A": 0.30, "B": 0.20},
		TwoSite: map[string]float64{"B/A": 0.50},
	}
	chs := FinalHoles(dimerSites, row, DefaultOptions())
	want := []struct {
		name  string
		w     float64
		sites [2]string
	}{
		{"A^-2", 0.30, [2]string{"A", "A"}},
		{"B^-2", 0.20, [2]string{"B", "B"}},
		{"A^-1 B^-1", 0.50, [2]string{"A", "B"}}, // key order normalized to site order
	}
	if len(chs) != len(want) {
		t.Fatalf("got %+v", chs)
	}
	for i, w := range want {
		c := chs[i]
		if c.Name != w.name || math.Abs(c.Weight-w.w) > 1e-12 ||
			len(c.Sites) != 2 || c.Sites[0] != w.sites[0] || c.Sites[1] != w.sites[1] {
			t.Errorf("channel[%d] = %+v, want %+v", i, c, w)
		}
	}
	got := CanonicalHoles(dimerSites)
	if len(got) != 3 || got[0] != "A^-2" || got[2] != "A^-1 B^-1" {
		t.Errorf("CanonicalHoles = %v", got)
	}
}

// dimerMO is a minimal two-atom sidecar: one AO per atom, orthonormal AOs, and
// the bonding / antibonding MOs (a ± b)/√2.
func dimerMO() *mo.Data {
	r := 1 / math.Sqrt2
	c := backend.NewMat(2, 2)
	c.Set(0, 0, r)
	c.Set(1, 0, r)
	c.Set(0, 1, r)
	c.Set(1, 1, -r)
	s := backend.NewMat(2, 2)
	s.Set(0, 0, 1)
	s.Set(1, 1, 1)
	return &mo.Data{NAO: 2, NMO: 2, C: c, S: s, AOAtom: []int{0, 1}, AtomNames: []string{"A", "B"}}
}

func sipSector(main []analyze.OrbWeight, ps float64) []analyze.SIPSector {
	return []analyze.SIPSector{{Irrep: 1, Spin: 2, States: []analyze.SIPState{{
		Index: 1, EnergyEV: 20, PSPercent: ps, Main: main,
	}}}}
}

// The hole's site share includes the cross terms between orbitals: an equal mix
// of the bonding and antibonding MO is a hole on A alone, which a per-orbital
// split (each MO half on A, half on B) would report as 50:50.
func TestBuildSIPHolesLocalizesMixedHole(t *testing.T) {
	r := 1 / math.Sqrt2
	spec, cov, err := BuildSIPHoles(sipSector([]analyze.OrbWeight{{Orbital: 1, Coeff: r}, {Orbital: 2, Coeff: r}}, 80),
		dimerMO(), dimerSites, SIPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(spec.Lines) != 2 {
		t.Fatalf("got %d lines, want 2 (nothing unresolved): %+v", len(spec.Lines), spec.Lines)
	}
	a, b := spec.Lines[0], spec.Lines[1]
	if a.Channel != "A^-1" || len(a.Sites) != 1 || a.Sites[0] != "A" || math.Abs(a.Intensity-0.80) > 1e-12 {
		t.Errorf("A line = %+v, want the whole 0.80 on A", a)
	}
	if b.Channel != "B^-1" || math.Abs(b.Intensity) > 1e-12 {
		t.Errorf("B line = %+v, want 0", b)
	}
	// Σ c² = 1 listed against ps/100 = 0.8 (rounding in a real document): clamped to ps.
	if cov.States != 1 || math.Abs(cov.Located-0.8) > 1e-12 || math.Abs(cov.Total-0.8) > 1e-12 {
		t.Errorf("coverage = %+v", cov)
	}
}

// Only the listed part of the hole is located: a hole in one delocalized MO puts
// its listed 0.81 evenly on the two sites, and the 0.09 of the pole strength the
// document does not list is unresolved rather than spread like the listed part.
func TestBuildSIPHolesLeavesUnlistedUnresolved(t *testing.T) {
	spec, cov, err := BuildSIPHoles(sipSector([]analyze.OrbWeight{{Orbital: 1, Coeff: 0.9}}, 90),
		dimerMO(), dimerSites, SIPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]float64{"A^-1": 0.405, "B^-1": 0.405, UnresolvedChannel: 0.09}
	if len(spec.Lines) != len(want) {
		t.Fatalf("got %+v", spec.Lines)
	}
	for _, l := range spec.Lines {
		if math.Abs(l.Intensity-want[l.Channel]) > 1e-12 {
			t.Errorf("%s = %.6f, want %.6f", l.Channel, l.Intensity, want[l.Channel])
		}
		if (l.Channel == UnresolvedChannel) != (len(l.Sites) == 0) {
			t.Errorf("%s carries sites %v", l.Channel, l.Sites)
		}
	}
	if math.Abs(cov.Located-0.81) > 1e-12 || math.Abs(cov.Total-0.90) > 1e-12 {
		t.Errorf("coverage = %+v", cov)
	}
	// A state listing no overlap is unresolved as a whole.
	spec, cov, err = BuildSIPHoles(sipSector(nil, 40), dimerMO(), dimerSites, SIPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(spec.Lines) != 1 || spec.Lines[0].Channel != UnresolvedChannel || math.Abs(spec.Lines[0].Intensity-0.4) > 1e-12 || cov.NoListed != 1 {
		t.Errorf("no-overlap state gave %+v (coverage %+v)", spec.Lines, cov)
	}
}

func TestBuildSIPHolesRejectsBadInput(t *testing.T) {
	if _, _, err := BuildSIPHoles(sipSector([]analyze.OrbWeight{{Orbital: 3, Coeff: 1}}, 90),
		dimerMO(), dimerSites, SIPOptions{}); err == nil {
		t.Error("an MO outside the sidecar must be rejected")
	}
	if _, _, err := BuildSIPHoles(sipSector([]analyze.OrbWeight{{Orbital: 1, Coeff: 1}}, 90),
		dimerMO(), []Site{{Name: "A"}}, SIPOptions{}); err == nil {
		t.Error("a sidecar atom in no site must be rejected")
	}
	if _, _, err := BuildSIPHoles(sipSector(nil, 90), nil, dimerSites, SIPOptions{}); err == nil {
		t.Error("a missing sidecar must be rejected")
	}
}

// BuildDIPHoles assumes no initial site: meta records none and every line
// carries its two hole sites.
func TestBuildDIPHolesCarriesSites(t *testing.T) {
	spec, _, err := BuildDIPHoles([]analyze.Sector{oneSector()}, groups(), DIPOptions{Classify: DefaultOptions()})
	if err != nil {
		t.Fatal(err)
	}
	if spec.Meta.InitialIonization.Atom != "" {
		t.Errorf("initial site = %q, want none", spec.Meta.InitialIonization.Atom)
	}
	var sum float64
	for _, l := range spec.Lines {
		sum += l.Intensity
		if len(l.Sites) != 2 {
			t.Errorf("line %s carries sites %v", l.Channel, l.Sites)
		}
	}
	if math.Abs(sum-0.8337) > 1e-9 {
		t.Errorf("intensity sum = %.6f, want 0.8337", sum)
	}
}
