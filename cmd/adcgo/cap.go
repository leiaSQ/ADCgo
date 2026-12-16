package main

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/leiaSQ/ADCgo/internal/adc/cap"
	"github.com/leiaSQ/ADCgo/internal/adc/fcidump"
	"github.com/leiaSQ/ADCgo/internal/adc/integrals"
	"github.com/leiaSQ/ADCgo/internal/adc/mo"
	"github.com/leiaSQ/ADCgo/internal/adc/mp"
	"github.com/leiaSQ/ADCgo/internal/adc/sip"
	"github.com/leiaSQ/ADCgo/internal/adc/spectrum"
	"github.com/leiaSQ/goHPC/backend"
)

// hartreeToEV and the meV form used in the CAP report.
const capHartreeEV = 27.211386245988

// capConfig is the -cap run: the decaying state of one vacancy as a complex pole of the
// SIP secular matrix with a box CAP (internal/adc/cap).
type capConfig struct {
	sip         sipConfig
	vacancySpec string
	sites       []spectrum.Site
	window      [2]float64 // hartree; used when hasWindow
	hasWindow   bool
	nmax        int
	etaMin      float64
	etaMax      float64
	nEta        int
}

// capBound is a state that carries the vacancy and has no stabilized pole.
type capBound struct {
	EnergyEV float64 `json:"energy_ev"`
	Weight   float64 `json:"vacancy_weight"`
}

// CAPDocument is the -cap output.
type CAPDocument struct {
	Method      string     `json:"method"`
	Order       int        `json:"order"`
	Vacancy     int        `json:"vacancy_orbital"`
	VacancyEps  float64    `json:"vacancy_orbital_energy_hartree"`
	TargetIrrep int        `json:"target_irrep"`
	Size        int        `json:"size"`
	Window      [2]float64 `json:"window_hartree"`
	WindowSize  int        `json:"window_states"`
	WindowRef   float64    `json:"window_vacancy_weight"` // share of the 1h configuration inside the window
	CapBox      [3]float64 `json:"cap_box_bohr"`
	CapCentre   [3]float64 `json:"cap_centre_bohr"`

	// Found reports whether a trajectory carrying the vacancy stabilizes. Resonance is
	// the uncorrected pole and Corrected the first-order corrected one (Riss & Meyer).
	Found     bool          `json:"found"`
	Resonance *capResonance `json:"resonance,omitempty"`
	Corrected *capResonance `json:"corrected,omitempty"`
	// MeanWidthMeV is the vacancy-weighted mean width of the stabilized poles with weight
	// >= 0.05, and MeanWeight the share of the vacancy they hold together.
	// BoundWeight is the share of the vacancy in trajectories with no stabilized pole, and
	// Bound lists those holding at least 0.05 of it.
	BoundWeight  float64           `json:"bound_weight"`
	Bound        []capBound        `json:"bound,omitempty"`
	MeanWidthMeV float64           `json:"mean_width_mev,omitempty"`
	MeanWeight   float64           `json:"mean_weight,omitempty"`
	Candidates   []capCandidate    `json:"candidates"`
	Etas         []float64         `json:"etas"`
	Diagnostics  []string          `json:"diagnostics,omitempty"`
	Timing       map[string]string `json:"timing"`
}

type capResonance struct {
	EnergyHartree float64 `json:"energy_hartree"`
	EnergyEV      float64 `json:"energy_ev"`
	WidthMeV      float64 `json:"width_mev"`
	LifetimeFs    float64 `json:"lifetime_fs"`
	Eta           float64 `json:"eta"`
	VelocityMeV   float64 `json:"velocity_mev"` // |η dE/dη| at the stabilization point
	Weight        float64 `json:"vacancy_weight"`
}

type capCandidate struct {
	Rank      int           `json:"rank"`
	Score     float64       `json:"score"`
	Resonance *capResonance `json:"resonance,omitempty"`
	Corrected *capResonance `json:"corrected,omitempty"`
	Points    []cap.Point   `json:"points"`
}

func toCapResonance(r cap.Resonance) *capResonance {
	out := &capResonance{
		EnergyHartree: r.Energy, EnergyEV: r.Energy * capHartreeEV,
		WidthMeV: r.Width * capHartreeEV * 1e3, Eta: r.Eta,
		VelocityMeV: r.Velocity * capHartreeEV * 1e3, Weight: r.Weight,
	}
	if r.Width > 0 {
		out.LifetimeFs = 0.6582119569 / (r.Width * capHartreeEV)
	}
	return out
}

// parseCapEta reads "min,max,n".
func parseCapEta(s string) (lo, hi float64, n int, err error) {
	f := strings.Split(s, ",")
	if len(f) != 3 {
		return 0, 0, 0, fmt.Errorf("bad -cap-eta %q (want min,max,n)", s)
	}
	if lo, err = strconv.ParseFloat(strings.TrimSpace(f[0]), 64); err != nil {
		return 0, 0, 0, fmt.Errorf("bad -cap-eta %q: %w", s, err)
	}
	if hi, err = strconv.ParseFloat(strings.TrimSpace(f[1]), 64); err != nil {
		return 0, 0, 0, fmt.Errorf("bad -cap-eta %q: %w", s, err)
	}
	if n, err = strconv.Atoi(strings.TrimSpace(f[2])); err != nil {
		return 0, 0, 0, fmt.Errorf("bad -cap-eta %q: %w", s, err)
	}
	return lo, hi, n, nil
}

// parseCapWindow reads "lo,hi" in hartree.
func parseCapWindow(s string) (w [2]float64, err error) {
	f := strings.Split(s, ",")
	if len(f) != 2 {
		return w, fmt.Errorf("bad -cap-window %q (want lo,hi in hartree)", s)
	}
	for i := range 2 {
		if w[i], err = strconv.ParseFloat(strings.TrimSpace(f[i]), 64); err != nil {
			return w, fmt.Errorf("bad -cap-window %q: %w", s, err)
		}
	}
	if w[1] <= w[0] {
		return w, fmt.Errorf("bad -cap-window %q: hi must exceed lo", s)
	}
	return w, nil
}

func runCAP(d *fcidump.Data, cfg capConfig) error {
	if cfg.sip.order != 2 && cfg.sip.order != 3 {
		return fmt.Errorf("-cap supports -order 2 (ADC(2)x) and 3; got %d", cfg.sip.order)
	}
	if cfg.sip.moPath == "" {
		return fmt.Errorf("-cap needs -mo: the sidecar carries the box-CAP integrals " +
			"(add a &cap section to the dump input)")
	}
	md, err := mo.ReadFile(cfg.sip.moPath)
	if err != nil {
		return err
	}
	if !md.HasCAP {
		return fmt.Errorf("-cap: %s has no CAP integrals; add a &cap section to the dump "+
			"input and run dump_fcidump.py again", cfg.sip.moPath)
	}
	if md.NMO != d.NORB {
		return fmt.Errorf("-cap: sidecar has %d MOs, FCIDUMP %d orbitals", md.NMO, d.NORB)
	}
	nocc := mp.NOcc(d)
	eps := mp.OrbitalEnergies(d, nocc)

	timing := map[string]string{}
	stage := func(name string, run func() error) error {
		t0 := time.Now()
		fmt.Fprintf(os.Stderr, "adcgo: cap: %s ...\n", name)
		err := run()
		dt := time.Since(t0).Round(time.Millisecond)
		timing[name] = dt.String()
		fmt.Fprintf(os.Stderr, "adcgo: cap: %s done in %s\n", name, dt)
		return err
	}

	// the vacancy, by index or @SITE.k
	vacancy := -1
	if symbolicOrbitals(cfg.vacancySpec) {
		r, err := newOrbitalResolver(eps[:nocc], md, cfg.sites)
		if err != nil {
			return err
		}
		idx, err := r.list(cfg.vacancySpec)
		if err != nil {
			return fmt.Errorf("-cap-init: %w", err)
		}
		if len(idx) != 1 {
			return fmt.Errorf("-cap-init %s names %d orbitals; the vacancy is one (use @SITE.k)",
				cfg.vacancySpec, len(idx))
		}
		vacancy = idx[0]
		fmt.Fprintf(os.Stderr, "adcgo: cap: -cap-init %s -> %s\n", cfg.vacancySpec, r.describe(vacancy))
	} else {
		v, err := strconv.Atoi(strings.TrimSpace(cfg.vacancySpec))
		if err != nil {
			return fmt.Errorf("bad -cap-init %q (want a 0-based occupied index or @SITE.k)", cfg.vacancySpec)
		}
		vacancy = v
	}
	if vacancy < 0 || vacancy >= nocc {
		return fmt.Errorf("-cap-init %d is not an occupied orbital (this system has %d)", vacancy, nocc)
	}

	orbSym, _, err := selectSymmetry(cfg.sip.sym, d)
	if err != nil {
		return err
	}
	targetSym := 0
	if orbSym != nil {
		targetSym = orbSym[vacancy] - 1
	}
	ints := integrals.New(d, nocc, orbSym)
	if cfg.sip.sig, err = buildSigma(cfg.sip, ints, eps, nocc, d.NORB); err != nil {
		return err
	}
	sp := sip.NewSpace(nocc, d.NORB, orbSym, targetSym)
	ref := -1
	for r := range sp.MainBlockSize() {
		if sp.Configs[r].Occ[0] == vacancy {
			ref = r
		}
	}
	if ref < 0 {
		return fmt.Errorf("-cap: orbital %d has no 1h configuration in irrep %d", vacancy, targetSym+1)
	}
	n := sp.Size()
	fmt.Fprintf(os.Stderr, "adcgo: cap: vacancy orbital %d (eps %.5f Eh), irrep %d, %d configurations (%d 1h)\n",
		vacancy, eps[vacancy], targetSym+1, n, sp.MainBlockSize())

	// The CAP acts on the outgoing electron only: occupied rows and columns are zeroed
	// (theADCcode cap_main.f90), so the bound core of every state is left untouched.
	wmo := backend.NewMat(d.NORB, d.NORB)
	for p := nocc; p < d.NORB; p++ {
		for q := nocc; q < d.NORB; q++ {
			wmo.Set(p, q, 0.5*(md.CapMO.At(p, q)+md.CapMO.At(q, p)))
		}
	}
	wop, err := sip.NewISRDipole(sp, wmo)
	if err != nil {
		return err
	}

	be := backend.Gonum{}
	var evals []float64
	var evecs backend.Mat
	if err := stage(fmt.Sprintf("dense secular matrix and eigenvectors (n = %d)", n), func() error {
		mx := sip.New(sp, ints, eps, cfg.sip.order, be)
		defer mx.Release()
		if cfg.sip.sig != nil {
			mx.SetStaticSelfEnergy(cfg.sip.sig)
		}
		m := mx.BuildMatrix()
		vals, vecs, err := cap.SymEig(m.Data, n)
		if err != nil {
			return err
		}
		evals, evecs = vals, backend.Mat{Rows: n, Cols: n, Data: vecs}
		return nil
	}); err != nil {
		return err
	}

	// The window: every state when the sector is small, otherwise the contiguous block of
	// nmax states holding the most of the vacancy's strength. The CAP couples states of nearby energy, and
	// the pole is built from the states around it.
	weight := func(k int) float64 { v := evecs.At(ref, k); return v * v }
	var centre float64
	for k := range n {
		centre += weight(k) * evals[k]
	}
	sel := make([]int, 0, n)
	switch {
	case cfg.hasWindow:
		for k := range n {
			if evals[k] >= cfg.window[0] && evals[k] <= cfg.window[1] {
				sel = append(sel, k)
			}
		}
	case n <= cfg.nmax:
		for k := range n {
			sel = append(sel, k)
		}
	default:
		// the contiguous block of nmax states that holds the most of the vacancy
		var run float64
		for k := range cfg.nmax {
			run += weight(k)
		}
		best, bestAt := run, 0
		for k := cfg.nmax; k < n; k++ {
			run += weight(k) - weight(k-cfg.nmax)
			if run > best {
				best, bestAt = run, k-cfg.nmax+1
			}
		}
		for k := bestAt; k < bestAt+cfg.nmax; k++ {
			sel = append(sel, k)
		}
	}
	if len(sel) < 2 {
		return fmt.Errorf("-cap: the window holds %d states", len(sel))
	}
	nw := len(sel)
	var inWindow float64
	for _, k := range sel {
		inWindow += weight(k)
	}
	fmt.Fprintf(os.Stderr, "adcgo: cap: window %.4f..%.4f Eh, %d of %d states, holding %.3f of the vacancy "+
		"(strength centre %.4f Eh)\n", evals[sel[0]], evals[sel[nw-1]], nw, n, inWindow, centre)

	prob := cap.Problem{E: make([]float64, nw), W: make([]float64, nw*nw), Ref: make([]float64, nw)}
	for a, k := range sel {
		prob.E[a] = evals[k]
		prob.Ref[a] = evecs.At(ref, k)
	}
	workers := runtime.GOMAXPROCS(0)
	if err := stage(fmt.Sprintf("projecting the CAP onto %d states", nw), func() error {
		// columns of X_w as contiguous host vectors
		cols := make([][]float64, nw)
		for a, k := range sel {
			c := make([]float64, n)
			for i := range n {
				c[i] = evecs.At(i, k)
			}
			cols[a] = c
		}
		var wg sync.WaitGroup
		next := make(chan int, nw)
		for a := range nw {
			next <- a
		}
		close(next)
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				y := make([]float64, n)
				for a := range next {
					wop.Apply(y, cols[a])
					for b := range nw {
						var s float64
						cb := cols[b]
						for i := range n {
							s += cb[i] * y[i]
						}
						prob.W[b*nw+a] = s
					}
				}
			}()
		}
		wg.Wait()
		// symmetrize the rounding
		for a := range nw {
			for b := range a {
				s := 0.5 * (prob.W[a*nw+b] + prob.W[b*nw+a])
				prob.W[a*nw+b], prob.W[b*nw+a] = s, s
			}
		}
		return nil
	}); err != nil {
		return err
	}

	fmt.Fprintf(os.Stderr, "adcgo: cap: complex eigensolver: %s\n", cap.Engine)
	opts := cap.Options{EtaMin: cfg.etaMin, EtaMax: cfg.etaMax, NEta: cfg.nEta, Workers: workers}
	var res *cap.Result
	if err := stage(fmt.Sprintf("eta sweep, %d strengths %.1e..%.1e", opts.NEta, opts.EtaMin, opts.EtaMax), func() error {
		res, err = cap.Sweep(prob, opts)
		return err
	}); err != nil {
		return err
	}

	doc := &CAPDocument{
		Method: "CAP-ADC, subspace projection", Order: cfg.sip.order, Vacancy: vacancy,
		VacancyEps: eps[vacancy], TargetIrrep: targetSym + 1, Size: n,
		Window: [2]float64{evals[sel[0]], evals[sel[nw-1]]}, WindowSize: nw, WindowRef: inWindow,
		CapBox: md.CapBox, CapCentre: md.CapCentre, Etas: res.Etas, Timing: timing,
	}
	const keep = 8
	for rank, tr := range res.Trajectories {
		if rank == keep {
			break
		}
		c := capCandidate{Rank: rank, Score: tr.Score, Points: tr.Points}
		if r, ok := tr.Uncorrected(); ok {
			c.Resonance = toCapResonance(r)
		}
		if r, ok := tr.Corrected(); ok {
			c.Corrected = toCapResonance(r)
		}
		doc.Candidates = append(doc.Candidates, c)
	}
	// The share of the vacancy in states the CAP does not turn into a pole: these do not
	// decay in this basis. A monomer's main line lands here, and that is the control.
	var boundShare float64
	for _, tr := range res.Trajectories {
		if _, ok := tr.Uncorrected(); ok || len(tr.Points) == 0 {
			continue
		}
		p0 := tr.Points[0]
		boundShare += p0.Weight
		if p0.Weight >= 0.05 {
			doc.Bound = append(doc.Bound, capBound{EnergyEV: p0.Re * hartreeToEV, Weight: p0.Weight})
		}
	}
	doc.BoundWeight = boundShare
	if len(doc.Bound) > 0 {
		fmt.Fprintf(os.Stderr, "adcgo: cap: states carrying the vacancy that do NOT decay (no stabilized pole), %.3f of the vacancy in all:\n", boundShare)
		for _, b := range doc.Bound {
			fmt.Fprintf(os.Stderr, "adcgo: cap:   %.3f   %8.4f eV\n", b.Weight, b.EnergyEV)
		}
	}
	if len(doc.Candidates) > 0 && doc.Candidates[0].Resonance != nil {
		best := doc.Candidates[0]
		doc.Found, doc.Resonance, doc.Corrected = true, best.Resonance, best.Corrected
		r := best.Resonance
		fmt.Fprintf(os.Stderr, "adcgo: cap: resonance E = %.6f Eh (%.4f eV), Gamma = %.3f meV (tau = %.1f fs) "+
			"at eta = %.2e; vacancy weight %.3f, |eta dE/d eta| = %.3f meV\n",
			r.EnergyHartree, r.EnergyEV, r.WidthMeV, r.LifetimeFs, r.Eta, r.Weight, r.VelocityMeV)
		if c := best.Corrected; c != nil {
			fmt.Fprintf(os.Stderr, "adcgo: cap: corrected  E = %.6f Eh (%.4f eV), Gamma = %.3f meV at eta = %.2e\n",
				c.EnergyHartree, c.EnergyEV, c.WidthMeV, c.Eta)
		}
		// Every stabilized pole that carries a visible share of the vacancy: an inner-valence
		// hole is usually several states, and each decays with its own width.
		fmt.Fprintln(os.Stderr, "adcgo: cap: stabilized poles carrying the vacancy (weight >= 0.05):")
		fmt.Fprintln(os.Stderr, "adcgo: cap:   weight   E (eV)     Gamma (meV)  corrected (meV)  eta        |eta dE/d eta| (meV)")
		var wsum, gsum float64
		for _, c := range doc.Candidates {
			if c.Resonance == nil || c.Resonance.Weight < 0.05 {
				continue
			}
			corr := "       -"
			if c.Corrected != nil {
				corr = fmt.Sprintf("%8.3f", c.Corrected.WidthMeV)
			}
			q := c.Resonance
			fmt.Fprintf(os.Stderr, "adcgo: cap:   %.3f   %8.4f   %9.3f    %s        %.2e   %.3f\n",
				q.Weight, q.EnergyEV, q.WidthMeV, corr, q.Eta, q.VelocityMeV)
			wsum += q.Weight
			gsum += q.Weight * q.WidthMeV
		}
		if wsum > 0 {
			doc.MeanWidthMeV, doc.MeanWeight = gsum/wsum, wsum
			fmt.Fprintf(os.Stderr, "adcgo: cap:   weight-averaged Gamma = %.3f meV over %.3f of the vacancy\n", gsum/wsum, wsum)
		}
		// honest flags, each a reason not to quote the number as is
		if boundShare > 2*wsum {
			doc.Diagnostics = append(doc.Diagnostics, fmt.Sprintf(
				"%.2f of the vacancy sits in states that do not decay, against %.2f in stabilized poles: "+
					"this hole is essentially stable here; the poles listed are weak satellites", boundShare, wsum))
		}
		if r.Weight < 0.3 {
			doc.Diagnostics = append(doc.Diagnostics, fmt.Sprintf(
				"the stabilized pole carries only %.2f of the vacancy: the hole is fragmented over several poles", r.Weight))
		}
		if r.VelocityMeV > 0.25*r.WidthMeV {
			doc.Diagnostics = append(doc.Diagnostics, fmt.Sprintf(
				"|eta dE/d eta| = %.3f meV is not small against Gamma = %.3f meV: the trajectory does not stabilize "+
					"(basis lacks continuum functions outside the box, or the box is too large)", r.VelocityMeV, r.WidthMeV))
		}
		if len(doc.Candidates) > 1 && doc.Candidates[1].Score > 0.5*best.Score {
			doc.Diagnostics = append(doc.Diagnostics, fmt.Sprintf(
				"a second trajectory carries %.2f of the vacancy against %.2f: two poles share the hole",
				doc.Candidates[1].Score, best.Score))
		}
		if inWindow < 0.9 {
			doc.Diagnostics = append(doc.Diagnostics, fmt.Sprintf(
				"the window holds only %.2f of the vacancy's strength; raise -cap-nmax or widen -cap-window", inWindow))
		}
	} else {
		doc.Diagnostics = append(doc.Diagnostics, "no trajectory carrying the vacancy stabilizes in the eta range")
		fmt.Fprintln(os.Stderr, "adcgo: cap: no stabilized resonance found")
	}
	for _, s := range doc.Diagnostics {
		fmt.Fprintf(os.Stderr, "adcgo: cap: note: %s\n", s)
	}
	return emitJSON(doc, cfg.sip.out)
}
