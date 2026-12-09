package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"gonum.org/v1/plot/vg"
)

// TestReadTDM checks that a -tdm document is flattened into the (energy,
// intensity, channel) spectrum the renderer expects: omega_ev → energy,
// osc → intensity, the three transition families → channels in canonical order,
// and non-positive oscillator strengths dropped.
func TestReadTDM(t *testing.T) {
	const doc = `{
	  "norb": 10, "order": 3,
	  "emissions": [
	    {"omega_ev": 12.5, "osc": 0.30},
	    {"omega_ev": 9.0,  "osc": 0.0}
	  ],
	  "photoionization": [
	    {"channels": [
	      {"omega_ev": 540.1, "osc": 0.80},
	      {"omega_ev": 545.6, "osc": 0.05},
	      {"omega_ev": 550.0, "osc": -1e-9}
	    ]}
	  ]
	}`
	path := filepath.Join(t.TempDir(), "tdm.json")
	if err := os.WriteFile(path, []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}

	s, err := readTDM(path)
	if err != nil {
		t.Fatalf("readTDM: %v", err)
	}
	if s.Meta.Kind != "tdm" || s.Meta.EnergyUnit != "eV" {
		t.Errorf("meta = %+v, want kind=tdm unit=eV", s.Meta)
	}

	// Two positive emission/photoionization lines survive; the osc=0 emission and
	// the negative photoionization channel are dropped.
	if len(s.Lines) != 3 {
		t.Fatalf("got %d lines, want 3: %+v", len(s.Lines), s.Lines)
	}
	got := map[string]int{}
	for _, l := range s.Lines {
		got[l.Channel]++
		if l.Intensity <= 0 {
			t.Errorf("line with non-positive intensity leaked: %+v", l)
		}
	}
	if got["emission"] != 1 || got["photoionization"] != 2 {
		t.Errorf("channel counts = %v, want emission:1 photoionization:2", got)
	}

	// Channels are only the present families, in canonical order.
	want := []string{"emission", "photoionization"}
	if len(s.Channels) != len(want) {
		t.Fatalf("channels = %v, want %v", s.Channels, want)
	}
	for i := range want {
		if s.Channels[i] != want[i] {
			t.Errorf("channels[%d] = %q, want %q", i, s.Channels[i], want[i])
		}
	}

	// The first emission maps omega_ev→energy and osc→intensity verbatim.
	var em *specLine
	for i := range s.Lines {
		if s.Lines[i].Channel == "emission" {
			em = &s.Lines[i]
			break
		}
	}
	if em == nil || em.Energy != 12.5 || em.Intensity != 0.30 {
		t.Errorf("emission line = %+v, want energy=12.5 intensity=0.30", em)
	}
}

// TestEESDiffSubtractsExactly pins the arithmetic of -mode ees-diff, which is the Meitner-Auger
// difference spectrum sigma_sys - scale*sigma_ref (dimer minus 2x counterpoise monomer).
//
// Using one spectrum as BOTH system and reference turns the physics into an identity the test can
// assert exactly, with no reference data: at scale 1 the difference must be identically zero, and at
// scale 2 it must be exactly the negated system curve. Both hold bit-for-bit because -xrange forces
// the two curves onto the same linspace grid, so the subtraction is element-wise with no
// interpolation — which is the property the mode's -xrange requirement exists to guarantee.
func TestEESDiffSubtractsExactly(t *testing.T) {
	dir := t.TempDir()
	spec := func(name, kind string, lines string) string {
		doc := `{"meta":{"kind":"` + kind + `","energy_unit":"eV","singlet_triplet_ratio":1,` +
			`"initial_ionization":{"atom":""},"irreps":["1"]},"channels":["states"],"lines":[` + lines + `]}`
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(doc), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	line := func(e, i float64) string {
		return fmt.Sprintf(`{"energy":%g,"intensity":%g,"channel":"states","spin":2,"irrep":1}`, e, i)
	}
	sip := spec("sip.json", "sip", line(20, 1.0)+","+line(26, 0.5))
	dip := spec("dip.json", "dip", line(32, 1.0)+","+line(38, 0.4))

	read := func(path string) (eps, sys, scaled, diff []float64) {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		for _, ln := range strings.Split(strings.TrimSpace(string(b)), "\n") {
			if strings.HasPrefix(ln, "#") {
				continue
			}
			f := strings.Split(ln, "\t")
			if len(f) != 4 {
				t.Fatalf("data row %q has %d fields, want 4", ln, len(f))
			}
			v := make([]float64, 4)
			for i := range f {
				if v[i], err = strconv.ParseFloat(f[i], 64); err != nil {
					t.Fatal(err)
				}
			}
			eps, sys, scaled, diff = append(eps, v[0]), append(sys, v[1]), append(scaled, v[2]), append(diff, v[3])
		}
		return
	}

	run := func(scale float64, tag string) (eps, sys, scaled, diff []float64) {
		data := filepath.Join(dir, tag+".tsv")
		err := runEESDiff(eesDiffParams{
			base: eesParams{
				sip: sip, dip: dip, out: filepath.Join(dir, tag+".png"),
				fwhm: 1.5, points: 128, pad: 5, xRange: "0-20",
				width: 6, height: 4, dpi: 72,
			},
			refSIP: sip, refDIP: dip, scale: scale, dataOut: data,
		})
		if err != nil {
			t.Fatalf("runEESDiff(scale=%g): %v", scale, err)
		}
		return read(data)
	}

	eps, sys, _, diff := run(1, "s1")
	if len(eps) != 128 {
		t.Fatalf("got %d grid points, want 128", len(eps))
	}
	if sum := 0.0; true {
		for _, v := range sys {
			sum += v
		}
		if sum <= 0 {
			t.Fatalf("system curve is all zero (sum %g); the test asserts nothing", sum)
		}
	}
	for i, v := range diff {
		if v != 0 {
			t.Fatalf("scale 1: diff[%d] = %g, want exactly 0", i, v)
		}
	}

	_, sys2, scaled2, diff2 := run(2, "s2")
	for i := range diff2 {
		if diff2[i] != -sys2[i] {
			t.Fatalf("scale 2: diff[%d] = %g, want exactly -system = %g", i, diff2[i], -sys2[i])
		}
		if scaled2[i] != 2*sys2[i] {
			t.Fatalf("scale 2: scaled[%d] = %g, want 2*system = %g", i, scaled2[i], 2*sys2[i])
		}
	}

	// The guards. Each would otherwise fail silently into a wrong difference.
	for _, tc := range []struct {
		name string
		p    eesDiffParams
		want string
	}{
		{"no xrange", eesDiffParams{base: eesParams{sip: sip, dip: dip, fwhm: 1, points: 8}, refSIP: sip, refDIP: dip, scale: 2}, "-xrange"},
		{"no reference", eesDiffParams{base: eesParams{sip: sip, dip: dip, fwhm: 1, points: 8, xRange: "0-20"}, scale: 2}, "-ref-sip"},
		{"no system", eesDiffParams{base: eesParams{fwhm: 1, points: 8, xRange: "0-20"}, refSIP: sip, refDIP: dip, scale: 2}, "-sip"},
		{"zero scale", eesDiffParams{base: eesParams{sip: sip, dip: dip, fwhm: 1, points: 8, xRange: "0-20"}, refSIP: sip, refDIP: dip}, "-ref-scale"},
	} {
		err := runEESDiff(tc.p)
		if err == nil {
			t.Errorf("%s: want an error mentioning %q, got nil", tc.name, tc.want)
		} else if !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: error %q does not mention %q", tc.name, err, tc.want)
		}
	}
}

// TestTwoSiteLines pins the independent-hole construction of the two-site double-ionization family,
// which is the term a monomer DIP calculation structurally cannot contain and therefore the reason a
// plain dimer - 2*monomer residual is large even with no interaction.
//
// The three properties are exact, so they are asserted exactly: ORDERED pairs (the two monomers are
// distinguishable, so i-on-A/j-on-B and its swap are different states) give N^2 lines and total
// weight w*(sum s)^2; energies are E_i + E_j + shift; and non-positive intensities are dropped
// rather than contributing a negative or zero-weight state.
func TestTwoSiteLines(t *testing.T) {
	sip := []specLine{
		{Energy: 10, Intensity: 0.5},
		{Energy: 12, Intensity: 0.25},
		{Energy: 20, Intensity: 0}, // dropped: no weight
		{Energy: 22, Intensity: -1},
	}
	const w, shift = 0.5, 4.2
	got := twoSiteLines(sip, w, shift)

	if len(got) != 4 { // 2 positive lines -> 2^2 ordered pairs
		t.Fatalf("got %d lines, want 4 (ordered pairs of the 2 positive SIP lines)", len(got))
	}
	// Total weight must be w*(sum of positive intensities)^2 = 0.5*(0.75)^2.
	sum := 0.0
	for _, l := range got {
		sum += l.Intensity
		if l.Channel != "two-site" {
			t.Errorf("channel = %q, want \"two-site\"", l.Channel)
		}
	}
	if want := w * 0.75 * 0.75; math.Abs(sum-want) > 1e-15 {
		t.Errorf("total two-site weight = %.17g, want %.17g", sum, want)
	}
	// The energies, including the shift, with their independent-hole weights.
	want := map[float64]float64{
		10 + 10 + shift: w * 0.5 * 0.5,
		10 + 12 + shift: w * 0.5 * 0.25, // appears twice (both orderings)
		12 + 12 + shift: w * 0.25 * 0.25,
	}
	seen := map[float64]float64{}
	for _, l := range got {
		seen[l.Energy] += l.Intensity
	}
	if len(seen) != 3 {
		t.Fatalf("got %d distinct energies, want 3: %v", len(seen), seen)
	}
	for e, wv := range want {
		mult := 1.0
		if e == 10+12+shift {
			mult = 2 // i<->j swap: two distinct states at the same energy
		}
		if math.Abs(seen[e]-mult*wv) > 1e-15 {
			t.Errorf("energy %.3g: weight %.17g, want %.17g", e, seen[e], mult*wv)
		}
	}

	// A zero/negative weight must not survive, and no line may sit at a dropped line's energy.
	for _, l := range got {
		if l.Intensity <= 0 {
			t.Errorf("line %+v has non-positive weight", l)
		}
		if l.Energy >= 20+20+shift {
			t.Errorf("line %+v is built from a dropped SIP line", l)
		}
	}
}

// TestEESDiffTwoSiteChangesReference checks the wiring: -ref-twosite must actually alter the
// reference curve (and so the residual), and its guard must fire. Without this the flag could be
// silently inert, which is the failure mode that matters -- the plot would look plausible and the
// physics conclusion would be wrong.
func TestEESDiffTwoSiteChangesReference(t *testing.T) {
	dir := t.TempDir()
	write := func(name, kind, lines string) string {
		doc := `{"meta":{"kind":"` + kind + `","energy_unit":"eV","singlet_triplet_ratio":1,` +
			`"initial_ionization":{"atom":""},"irreps":["1"]},"channels":["states"],"lines":[` + lines + `]}`
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(doc), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	line := func(e, i float64) string {
		return fmt.Sprintf(`{"energy":%g,"intensity":%g,"channel":"states","spin":2,"irrep":1}`, e, i)
	}
	sip := write("sip.json", "sip", line(10, 1.0)+","+line(14, 0.6))
	dip := write("dip.json", "dip", line(26, 1.0)+","+line(31, 0.5))

	run := func(twoSite bool, tag string) []float64 {
		data := filepath.Join(dir, tag+".tsv")
		err := runEESDiff(eesDiffParams{
			base: eesParams{
				sip: sip, dip: dip, out: filepath.Join(dir, tag+".png"),
				fwhm: 1.5, points: 64, pad: 5, xRange: "0-12",
				width: 6, height: 4, dpi: 72,
			},
			refSIP: sip, refDIP: dip, scale: 2, dataOut: data,
			twoSite: twoSite, twoSiteWeight: 0.5, twoSiteShift: 0,
		})
		if err != nil {
			t.Fatalf("runEESDiff(twoSite=%v): %v", twoSite, err)
		}
		b, err := os.ReadFile(data)
		if err != nil {
			t.Fatal(err)
		}
		var ref []float64
		for _, ln := range strings.Split(strings.TrimSpace(string(b)), "\n") {
			if strings.HasPrefix(ln, "#") {
				continue
			}
			f := strings.Split(ln, "\t")
			v, err := strconv.ParseFloat(f[2], 64) // the scaled reference column
			if err != nil {
				t.Fatal(err)
			}
			ref = append(ref, v)
		}
		return ref
	}

	without, with := run(false, "off"), run(true, "on")
	if len(without) != len(with) {
		t.Fatalf("grid lengths differ: %d vs %d", len(without), len(with))
	}
	same := true
	for i := range with {
		if with[i] != without[i] {
			same = false
			break
		}
	}
	if same {
		t.Error("-ref-twosite left the reference curve bit-identical; the flag is inert")
	}

	// Guard: the weight must be positive, or the flag would quietly contribute nothing.
	err := runEESDiff(eesDiffParams{
		base:   eesParams{sip: sip, dip: dip, fwhm: 1, points: 8, xRange: "0-12"},
		refSIP: sip, refDIP: dip, scale: 2, twoSite: true, twoSiteWeight: 0,
	})
	if err == nil || !strings.Contains(err.Error(), "-twosite-weight") {
		t.Errorf("want a -twosite-weight error, got %v", err)
	}
}

// Both-direction spectra carry channels that are equal by construction (ICD:A->B and
// ICD:B->A); the later copy must be dashed or it hides the earlier one completely.
func TestCoincidentDashes(t *testing.T) {
	icd := []float64{0, 1, 2, 1}
	curves := map[string][]float64{
		"ICD:A->B":        icd,
		"ICD:B->A":        {0, 1, 2 * (1 + 1e-12), 1},
		"Meitner-Auger@A": {0, 3, 1, 0},
		"ETMD(2):B->A":    {0, 3, 1, 0},
		"ETMD(2):A->B":    {0, 3, 1.1, 0},
	}
	order := []string{"Meitner-Auger@A", "ICD:A->B", "ICD:B->A", "ETMD(2):A->B", "ETMD(2):B->A"}
	d := coincidentDashes(order, curves)
	for _, ch := range []string{"Meitner-Auger@A", "ICD:A->B", "ETMD(2):A->B"} {
		if d[ch] != nil {
			t.Errorf("%s is the first of its curve and must stay solid, got %v", ch, d[ch])
		}
	}
	for _, ch := range []string{"ICD:B->A", "ETMD(2):B->A"} {
		if d[ch] == nil {
			t.Errorf("%s coincides with an earlier curve and must be dashed", ch)
		}
	}
}

// The key gap is sized from layoutKey, so every entry must land in some row. A key too
// wide for one row becomes a grid with a row per decay family; one that fits stays a row.
func TestLayoutKeyFamilyRows(t *testing.T) {
	order := []string{"Meitner-Auger@A", "Meitner-Auger@B", "ICD:A->B", "ICD:B->A",
		"ETMD(2):A->B", "ETMD(2):B->A", unresolvedChannel}
	lay := layoutKey(4.5*vg.Inch, "(c)", order, keyFamily)
	if lay.lh <= 0 || len(lay.colW) != 2 || lay.width > 4.5*vg.Inch {
		t.Fatalf("layout %+v", lay)
	}
	want := [][]string{order[0:2], order[2:4], order[4:6], order[6:]}
	if len(lay.rows) != len(want) {
		t.Fatalf("rows = %v, want %v", lay.rows, want)
	}
	for i := range want {
		if strings.Join(lay.rows[i], "|") != strings.Join(want[i], "|") {
			t.Errorf("row %d = %v, want %v", i, lay.rows[i], want[i])
		}
	}
	// Families of one fill rows instead of taking a row each.
	mech := layoutKey(4.5*vg.Inch, "", []string{"Meitner-Auger", "ICD", "ETMD(2)", unresolvedChannel}, keyFamily)
	if len(mech.rows) != 2 || len(mech.rows[0]) != 3 {
		t.Errorf("mechanism key rows = %v, want three entries then one", mech.rows)
	}
	one := layoutKey(6*vg.Inch, "", order[:3], keyFamily)
	if len(one.rows) != 1 || one.colW != nil {
		t.Errorf("three entries in 6 in should be one natural row, got %+v", one)
	}
}

func TestLabelRuns(t *testing.T) {
	for _, tc := range []struct {
		label string
		want  []labelRun
	}{
		{"A^-1 B^-1", []labelRun{{text: "A"}, {text: "1", sup: true, neg: true}, {text: " B"}, {text: "1", sup: true, neg: true}}},
		{"ICD:A->B", []labelRun{{text: "ICD:A"}, {arrow: true}, {text: "B"}}},
		{"Meitner-Auger@A", []labelRun{{text: "Meitner-Auger@A"}}},
		{"x^y", []labelRun{{text: "x^y"}}},
	} {
		got := labelRuns(tc.label)
		if len(got) != len(tc.want) {
			t.Errorf("%q: runs = %+v, want %+v", tc.label, got, tc.want)
			continue
		}
		for i := range tc.want {
			if got[i] != tc.want[i] {
				t.Errorf("%q: run %d = %+v, want %+v", tc.label, i, got[i], tc.want[i])
			}
		}
	}
	// Every character handed to the font must be ASCII: the PDF backend's one-byte
	// text encoding garbles anything else.
	for _, label := range []string{"A^-2", "ETMD(2):A->B", "A^-1 B^-1", unresolvedChannel} {
		for _, r := range labelRuns(label) {
			for _, c := range r.text {
				if c > 0x7e {
					t.Errorf("%q: run %q holds non-ASCII %q", label, r.text, c)
				}
			}
		}
	}
}

// Hole classes take the hue of the mechanism they are the final states of, and the two
// one-site classes are two shades of it.
func TestHoleClassColors(t *testing.T) {
	_, dip := holeSpectra()
	fam := holeClassFamily(dip)
	if fam == nil || fam("A^-2") != "Meitner-Auger" || fam("B^-2") != "Meitner-Auger" || fam("A^-1 B^-1") != "ICD" {
		t.Fatal("hole classes not mapped to their final-state family")
	}
	col := channelColorsBy([]string{"A^-2", "B^-2", "A^-1 B^-1"}, fam)
	if col["A^-1 B^-1"] != palette(1) {
		t.Errorf("two-site class = %v, want the ICD hue %v", col["A^-1 B^-1"], palette(1))
	}
	if col["A^-2"] == col["B^-2"] || col["A^-2"] == palette(1) {
		t.Errorf("one-site classes = %v, %v: want two shades of the Meitner-Auger hue", col["A^-2"], col["B^-2"])
	}
	if holeClassFamily(&spectrum{Lines: []specLine{{Channel: "ICD:A->B"}}}) != nil {
		t.Error("a spectrum without hole sites is not hole-resolved")
	}
}

func TestDecayChannelNames(t *testing.T) {
	for _, tc := range []struct{ x, a, b, want string }{
		{"A", "A", "A", "Meitner-Auger@A"},
		{"A", "B", "B", "ETMD(2):A->B"},
		{"A", "A", "B", "ICD:A->B"},
		{"A", "B", "A", "ICD:A->B"},
		{"A", "B", "C", "ETMD(3)@A"},
	} {
		if got := decayChannel(tc.x, tc.a, tc.b); got != tc.want {
			t.Errorf("decayChannel(%s, %s, %s) = %q, want %q", tc.x, tc.a, tc.b, got, tc.want)
		}
	}
}

// holeSpectra is a two-site system whose initial holes are NOT symmetric: the 25 eV SIP
// state has its hole mostly on A, the 27 eV one entirely on B.
func holeSpectra() (*spectrum, *spectrum) {
	sip := &spectrum{Lines: []specLine{
		{Energy: 25, Intensity: 0.6, Channel: "A^-1", Sites: []string{"A"}},
		{Energy: 25, Intensity: 0.2, Channel: "B^-1", Sites: []string{"B"}},
		{Energy: 27, Intensity: 0.0, Channel: "A^-1", Sites: []string{"A"}},
		{Energy: 27, Intensity: 0.5, Channel: "B^-1", Sites: []string{"B"}},
	}}
	dip := &spectrum{Lines: []specLine{
		{Energy: 18, Intensity: 0.3, Channel: "A^-2", Sites: []string{"A", "A"}},
		{Energy: 19, Intensity: 0.2, Channel: "B^-2", Sites: []string{"B", "B"}},
		{Energy: 17, Intensity: 0.5, Channel: "A^-1 B^-1", Sites: []string{"A", "B"}},
	}}
	dip.Meta.SingletTripletRatio = 1
	return sip, dip
}

// The directional curves are a split of the undirected spectrum: they add up to it, and
// they differ between directions because the initial holes do.
func TestDirectionalSigmasSplitTheTotal(t *testing.T) {
	sip, dip := holeSpectra()
	cp := eesCurveParams{fwhm: 1, points: 400, pad: 3, xRange: "0-12", absolute: true}
	total, err := eesElectronCurve(sip, dip, cp)
	if err != nil {
		t.Fatal(err)
	}
	cp.decay = splitDirectional
	dir, err := eesElectronCurve(sip, dip, cp)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"Meitner-Auger@A", "Meitner-Auger@B", "ICD:A->B", "ICD:B->A", "ETMD(2):A->B", "ETMD(2):B->A"}
	if strings.Join(dir.order, ",") != strings.Join(want, ",") {
		t.Fatalf("order = %v, want %v", dir.order, want)
	}
	peak := 0.0
	for i := range total.eGrid {
		var tot, sum float64
		for _, ch := range total.order {
			tot += total.sigmas[ch][i]
		}
		for _, ch := range dir.order {
			sum += dir.sigmas[ch][i]
		}
		peak = math.Max(peak, tot)
		if math.Abs(tot-sum) > 1e-12*math.Max(1, tot) {
			t.Fatalf("eps=%.3f: directional sum %.15g, undirected %.15g", total.eGrid[i], sum, tot)
		}
	}
	if peak == 0 {
		t.Fatal("empty spectrum: the test window misses the decay")
	}
	if coincidentDashes([]string{"ICD:A->B", "ICD:B->A"}, dir.sigmas)["ICD:B->A"] != nil {
		t.Error("ICD:A->B and ICD:B->A coincide although the initial holes differ")
	}
}

// The SIP share adcgo could not locate gets no direction: it is its own curve, and the
// split still sums to the undirected total.
func TestDirectionalKeepsUnresolvedApart(t *testing.T) {
	sip, dip := holeSpectra()
	sip.Lines = append(sip.Lines, specLine{Energy: 26, Intensity: 0.3, Channel: unresolvedChannel})
	cp := eesCurveParams{fwhm: 1, points: 400, pad: 3, xRange: "0-12", absolute: true}
	total, err := eesElectronCurve(sip, dip, cp)
	if err != nil {
		t.Fatal(err)
	}
	cp.decay = splitDirectional
	dir, err := eesElectronCurve(sip, dip, cp)
	if err != nil {
		t.Fatal(err)
	}
	if last := dir.order[len(dir.order)-1]; last != unresolvedChannel {
		t.Fatalf("order = %v, want the unresolved curve last", dir.order)
	}
	if maxSlice(dir.sigmas[unresolvedChannel]) <= 0 {
		t.Error("the unresolved share draws an empty curve")
	}
	for i := range total.eGrid {
		var tot, sum float64
		for _, ch := range total.order {
			tot += total.sigmas[ch][i]
		}
		for _, ch := range dir.order {
			sum += dir.sigmas[ch][i]
		}
		if math.Abs(tot-sum) > 1e-12*math.Max(1, tot) {
			t.Fatalf("eps=%.3f: directional sum %.15g, undirected %.15g", total.eGrid[i], sum, tot)
		}
	}
	if err := checkHoleSites(sip, 1, "sip"); err != nil {
		t.Errorf("an unresolved SIP line must be accepted: %v", err)
	}
}

// Summed over directions the curves are the mechanisms, and they still add up to the
// undirected total. With two sites an unresolved vacancy decaying into the two-site
// class is ICD either way; only its decay into one-site classes stays unresolved.
func TestMechanismSigmasSumDirections(t *testing.T) {
	sip, dip := holeSpectra()
	sip.Lines = append(sip.Lines, specLine{Energy: 26, Intensity: 0.3, Channel: unresolvedChannel})
	cp := eesCurveParams{fwhm: 1, points: 400, pad: 3, xRange: "0-12", absolute: true}
	cp.decay = splitDirectional
	dir, err := eesElectronCurve(sip, dip, cp)
	if err != nil {
		t.Fatal(err)
	}
	cp.decay = splitMechanism
	mech, err := eesElectronCurve(sip, dip, cp)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"Meitner-Auger", "ICD", "ETMD(2)", unresolvedChannel}
	if strings.Join(mech.order, ",") != strings.Join(want, ",") {
		t.Fatalf("order = %v, want %v", mech.order, want)
	}
	for i := range mech.eGrid {
		ma := dir.sigmas["Meitner-Auger@A"][i] + dir.sigmas["Meitner-Auger@B"][i]
		etmd := dir.sigmas["ETMD(2):A->B"][i] + dir.sigmas["ETMD(2):B->A"][i]
		if math.Abs(mech.sigmas["Meitner-Auger"][i]-ma) > 1e-12 || math.Abs(mech.sigmas["ETMD(2)"][i]-etmd) > 1e-12 {
			t.Fatalf("eps=%.3f: mechanism curves are not the sums over directions", mech.eGrid[i])
		}
		var a, b float64
		for _, ch := range dir.order {
			a += dir.sigmas[ch][i]
		}
		for _, ch := range mech.order {
			b += mech.sigmas[ch][i]
		}
		if math.Abs(a-b) > 1e-12*math.Max(1, a) {
			t.Fatalf("eps=%.3f: mechanism sum %.15g, directional sum %.15g", mech.eGrid[i], b, a)
		}
		// The located ICD alone is less than the mechanism's curve, which also holds
		// the unresolved vacancies' decay into the two-site class.
		if icd := dir.sigmas["ICD:A->B"][i] + dir.sigmas["ICD:B->A"][i]; mech.sigmas["ICD"][i] < icd-1e-12 {
			t.Fatalf("eps=%.3f: ICD %.6g below its located part %.6g", mech.eGrid[i], mech.sigmas["ICD"][i], icd)
		}
	}
}

// Panel (b): a one-site stick is Meitner-Auger to the extent the vacancies feeding it
// sit on its own site and ETMD(2) to the extent they sit on the other; a two-site stick
// of a two-site system is ICD whole; the parts of a stick sum to it.
func TestMechanismSticksFollowTheVacancy(t *testing.T) {
	sip, dip := holeSpectra()
	// One SIP state far above every final state: 0.6 on A, 0.2 on B, 0.2 unresolved.
	sip.Lines = []specLine{
		{Energy: 30, Intensity: 0.6, Channel: "A^-1", Sites: []string{"A"}},
		{Energy: 30, Intensity: 0.2, Channel: "B^-1", Sites: []string{"B"}},
		{Energy: 30, Intensity: 0.2, Channel: unresolvedChannel},
	}
	st, err := newEESSetup(sip, dip, eesCurveParams{fwhm: 1, points: 600, pad: 3})
	if err != nil {
		t.Fatal(err)
	}
	sites, _, _ := holeSites(sip, dip)
	lines, order := mechanismSticks(dip.Lines, sites, newVacancyFeed(sip, sites, st))
	if strings.Join(order, ",") != "Meitner-Auger,ICD,ETMD(2),"+unresolvedChannel {
		t.Fatalf("order = %v", order)
	}
	got := map[string]float64{}
	for _, l := range lines {
		got[fmt.Sprintf("%g/%s", l.Energy, l.Channel)] += l.Intensity
	}
	for key, want := range map[string]float64{
		"18/Meitner-Auger": 0.3 * 0.6, "18/ETMD(2)": 0.3 * 0.2, "18/" + unresolvedChannel: 0.3 * 0.2, // A^-2
		"19/Meitner-Auger": 0.2 * 0.2, "19/ETMD(2)": 0.2 * 0.6, "19/" + unresolvedChannel: 0.2 * 0.2, // B^-2
		"17/ICD": 0.5, // A^-1 B^-1, whatever the vacancy
	} {
		if math.Abs(got[key]-want) > 1e-9 {
			t.Errorf("%s = %.9f, want %.9f", key, got[key], want)
		}
	}
	if len(got) != 7 {
		t.Errorf("unexpected sticks: %v", got)
	}

	// A final state above every SIP state is fed by nothing: unassigned, not guessed.
	dip.Lines = append(dip.Lines, specLine{Energy: 45, Intensity: 0.1, Channel: "A^-2", Sites: []string{"A", "A"}})
	st, _ = newEESSetup(sip, dip, eesCurveParams{fwhm: 1, points: 600, pad: 3})
	lines, _ = mechanismSticks(dip.Lines, sites, newVacancyFeed(sip, sites, st))
	for _, l := range lines {
		if l.Energy == 45 && l.Channel != unresolvedChannel {
			t.Errorf("unreachable final state labelled %s", l.Channel)
		}
	}
}

func TestCommonMechanism(t *testing.T) {
	two, three := []string{"A", "B"}, []string{"A", "B", "C"}
	if m := commonMechanism(two, "A", "B"); m != "ICD" {
		t.Errorf("two sites, two-site state: %q, want ICD", m)
	}
	if m := commonMechanism(two, "A", "A"); m != "" {
		t.Errorf("a one-site state depends on the vacancy, got %q", m)
	}
	if m := commonMechanism(three, "A", "B"); m != "" {
		t.Errorf("three sites: ICD or ETMD(3) depending on the vacancy, got %q", m)
	}
}

func TestCheckHoleSites(t *testing.T) {
	sip, dip := holeSpectra()
	if err := checkHoleSites(sip, 1, "sip"); err != nil {
		t.Error(err)
	}
	if err := checkHoleSites(dip, 2, "dip"); err != nil {
		t.Error(err)
	}
	bare := &spectrum{Lines: []specLine{{Energy: 20, Intensity: 1, Channel: "states"}}}
	if err := checkHoleSites(bare, 1, "bare"); err == nil {
		t.Error("a spectrum without hole sites must be rejected")
	}
}
