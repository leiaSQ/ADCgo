package spectrum

import (
	"fmt"
	"math"
	"sort"
	"strconv"

	"github.com/leiaSQ/ADCgo/internal/adc/analyze"
	"github.com/leiaSQ/ADCgo/internal/adc/mo"
)

// DIPOptions configures BuildDIP. Classify carries the channel thresholds; the
// remaining fields populate Meta. SingletTripletRatio is recorded for the
// plotting layer only — intensities are never pre-weighted by it here.
type DIPOptions struct {
	InitialAtom         string
	InitialOrbital      string
	Classify            Options
	SingletTripletRatio float64
	Molecule            string
	Basis               string
	PointGroup          string
	SourceFiles         []string
}

// BuildDIP classifies every state in every solved sector against the initial
// site and flattens the result into a Spectrum. Each state's population is first
// discounted for passive columns and folded into the user-defined sites
// (Regroup) before classification. States with no atom-resolved population
// (Pop == nil, i.e. the sector was solved without an MO sidecar) are skipped and
// their count returned so callers can warn.
//
// sites is the decay-unit grouping of the population columns (each column its own
// site by default); it fixes the canonical channel ordering and is validated to
// contain opts.InitialAtom.
func BuildDIP(secs []analyze.Sector, sites []Site, opts DIPOptions) (spec *Spectrum, skipped int, err error) {
	if err := ValidateInitialAtom(opts.InitialAtom, sites); err != nil {
		return nil, 0, err
	}

	spec = &Spectrum{
		Meta: Meta{
			Kind:                "dip",
			Molecule:            opts.Molecule,
			Basis:               opts.Basis,
			PointGroup:          opts.PointGroup,
			InitialIonization:   Ionization{Atom: opts.InitialAtom, Orbital: opts.InitialOrbital},
			Irreps:              dipIrrepLabels(secs),
			EnergyUnit:          "eV",
			SingletTripletRatio: opts.SingletTripletRatio,
			SourceFiles:         opts.SourceFiles,
		},
		Channels: CanonicalChannels(opts.InitialAtom, sites),
	}

	passive := PassiveSet(sites)
	for _, sec := range secs {
		for i := range sec.States {
			s := &sec.States[i]
			if s.Pop == nil {
				skipped++
				continue
			}
			ref := fmt.Sprintf("irrep%d/s%d/#%d", sec.Irrep, sec.Spin, s.Index)
			row := Row{OneSite: s.Pop.OneSite, TwoSite: s.Pop.TwoSite, EnergyEV: s.EnergyEV}
			row = Regroup(Discount(row, passive), sites)
			for _, ch := range Classify(opts.InitialAtom, sites, row, opts.Classify) {
				spec.Lines = append(spec.Lines, Line{
					Energy:    s.EnergyEV,
					Intensity: ch.Weight,
					Channel:   ch.Name,
					Spin:      sec.Spin,
					Irrep:     sec.Irrep,
					StateRef:  ref,
					PSPercent: s.PSPercent,
				})
			}
		}
	}
	return spec, skipped, nil
}

// BuildDIPHoles is BuildDIP without an initial site: every state's population,
// discounted for passive columns and folded into the sites, is split by where its
// two holes sit (FinalHoles: A^-2, A^-1 B^-1), and each line carries those sites.
// opts.InitialAtom and opts.InitialOrbital are not used. A final state does not
// record where the initial vacancy was, so this is the form whose decay
// directions a plotting layer can resolve from the initial states' own holes
// (BuildSIPHoles) instead of assuming them. States without a population are
// skipped and counted, as in BuildDIP.
func BuildDIPHoles(secs []analyze.Sector, sites []Site, opts DIPOptions) (spec *Spectrum, skipped int, err error) {
	if len(sites) == 0 {
		return nil, 0, fmt.Errorf("a hole-resolved spectrum needs at least one site")
	}
	spec = &Spectrum{
		Meta: Meta{
			Kind:                "dip",
			Molecule:            opts.Molecule,
			Basis:               opts.Basis,
			PointGroup:          opts.PointGroup,
			Irreps:              dipIrrepLabels(secs),
			EnergyUnit:          "eV",
			SingletTripletRatio: opts.SingletTripletRatio,
			SourceFiles:         opts.SourceFiles,
		},
		Channels: CanonicalHoles(sites),
	}
	passive := PassiveSet(sites)
	for _, sec := range secs {
		for i := range sec.States {
			s := &sec.States[i]
			if s.Pop == nil {
				skipped++
				continue
			}
			ref := fmt.Sprintf("irrep%d/s%d/#%d", sec.Irrep, sec.Spin, s.Index)
			row := Row{OneSite: s.Pop.OneSite, TwoSite: s.Pop.TwoSite, EnergyEV: s.EnergyEV}
			row = Regroup(Discount(row, passive), sites)
			for _, ch := range FinalHoles(sites, row, opts.Classify) {
				spec.Lines = append(spec.Lines, Line{
					Energy:    s.EnergyEV,
					Intensity: ch.Weight,
					Channel:   ch.Name,
					Spin:      sec.Spin,
					Irrep:     sec.Irrep,
					StateRef:  ref,
					PSPercent: s.PSPercent,
					Sites:     ch.Sites,
				})
			}
		}
	}
	return spec, skipped, nil
}

// SIPHoleCoverage summarizes how much of the pole strength the hole analysis of
// BuildSIPHoles could locate: a solver document lists only the main-space overlaps
// above its coefficient threshold (-coeff-thresh), so Σ coeff² falls short of
// ps/100, and a state whose every overlap is below it lists none.
type SIPHoleCoverage struct {
	States   int     // states with a positive pole strength
	Located  float64 // Σ over states of the located share (Σ listed coeff²)
	Total    float64 // Σ over states of ps/100
	NoListed int     // states that list no overlap at all
}

// UnresolvedChannel labels the part of a SIP state's pole strength whose hole site
// BuildSIPHoles cannot locate. Its lines carry no Sites.
const UnresolvedChannel = "vacancy site unresolved"

// BuildSIPHoles splits every single-ionization state by where its hole sits, one
// line per (state, site) labelled HoleName1 ("A^-1") and carrying [A] in Sites.
//
// The hole of a state is its main-space (1h) amplitude vector over the MOs, the
// listed overlaps <i|: c_i. In the AO basis it is v = Σ_i c_i C_i, and its share
// on site A is the Mulliken charge q_A = Σ_{p in A} v_p (S v)_p: the one-hole form
// of the analysis BuildDIP's populations come from, cross terms between orbitals
// included. A labelled sidecar instead assigns each MO to one atom (the IAO
// assignment the Fano layer uses) and q_A = Σ_{i on A} c_i². Passive columns
// belong to their site here: a hole there is still a vacancy on that unit.
//
// Only the overlaps the document lists can be located: the site lines hold the
// population of the listed part of the hole, Σ_A q_A = Σ listed coeff², and are
// NOT scaled up to the pole strength, since that would assume the unlisted part
// of the hole sits where the listed part does. The rest, ps/100 - Σ listed coeff²,
// is one UnresolvedChannel line per state with no Sites. A state's lines thus
// sum to ps/100, its bare-spectrum intensity. A threshold c hides at most
// n·c² of a state (n main-space orbitals), so the unresolved share of a state
// of pole strength ps is bounded by n·c²·100/ps: choose c from the weakest
// state kept (-ps-thresh) and the share that may stay unresolved.
func BuildSIPHoles(secs []analyze.SIPSector, md *mo.Data, sites []Site, opts SIPOptions) (*Spectrum, SIPHoleCoverage, error) {
	var cov SIPHoleCoverage
	if md == nil {
		return nil, cov, fmt.Errorf("a hole-resolved SIP spectrum needs the MO sidecar (-mo)")
	}
	if len(sites) == 0 {
		return nil, cov, fmt.Errorf("a hole-resolved spectrum needs at least one site")
	}
	siteIdx := make(map[string]int, len(sites))
	for i, s := range sites {
		if len(s.Members) == 0 {
			siteIdx[s.Name] = i
		}
		for _, m := range s.Members {
			siteIdx[m] = i
		}
	}
	atomSite := make([]int, len(md.AtomNames))
	for a, name := range md.AtomNames {
		i, ok := siteIdx[name]
		if !ok {
			return nil, cov, fmt.Errorf("sidecar atom %q is in no site", name)
		}
		atomSite[a] = i
	}

	spec := &Spectrum{
		Meta: Meta{
			Kind:        "sip",
			Molecule:    opts.Molecule,
			Basis:       opts.Basis,
			PointGroup:  opts.PointGroup,
			Irreps:      sipIrrepLabels(secs),
			EnergyUnit:  "eV",
			SourceFiles: opts.SourceFiles,
		},
	}
	for _, s := range sites {
		spec.Channels = append(spec.Channels, HoleName1(s.Name))
	}
	spec.Channels = append(spec.Channels, UnresolvedChannel)

	nao := md.NAO
	v := make([]float64, nao)
	q := make([]float64, len(sites))
	for _, sec := range secs {
		for i := range sec.States {
			st := &sec.States[i]
			if st.PSPercent <= 0 {
				continue
			}
			ps := st.PSPercent / 100
			ref := fmt.Sprintf("irrep%d/s%d/#%d", sec.Irrep, sec.Spin, st.Index)
			line := func(intensity float64, channel string, sites []string) Line {
				return Line{Energy: st.EnergyEV, Intensity: intensity, Channel: channel, Spin: sec.Spin,
					Irrep: sec.Irrep, StateRef: ref, PSPercent: st.PSPercent, Sites: sites}
			}
			cov.States++
			cov.Total += ps
			if len(st.Main) == 0 {
				cov.NoListed++
				spec.Lines = append(spec.Lines, line(ps, UnresolvedChannel, nil))
				continue
			}
			for k := range q {
				q[k] = 0
			}
			var listed float64
			for _, w := range st.Main {
				col := w.Orbital - 1
				if col < 0 || col >= md.NMO {
					return nil, cov, fmt.Errorf("state %d of irrep %d lists MO %d, outside the sidecar's %d MOs",
						st.Index, sec.Irrep, w.Orbital, md.NMO)
				}
				listed += w.Coeff * w.Coeff
			}
			if md.HasLabels {
				for _, w := range st.Main {
					a := md.OrbAtom[w.Orbital-1]
					if a < 0 || a >= len(atomSite) {
						return nil, cov, fmt.Errorf("MO %d is not assigned to an atom in the labelled sidecar", w.Orbital)
					}
					q[atomSite[a]] += w.Coeff * w.Coeff
				}
			} else {
				for p := range v {
					v[p] = 0
				}
				for _, w := range st.Main {
					col := w.Orbital - 1
					for p := range nao {
						v[p] += w.Coeff * md.C.At(p, col)
					}
				}
				for p := range nao {
					a := md.AOAtom[p]
					if a < 0 || a >= len(atomSite) || v[p] == 0 {
						continue
					}
					var sv float64
					for r := range nao {
						sv += md.S.At(p, r) * v[r]
					}
					q[atomSite[a]] += v[p] * sv
				}
			}
			// Σ_A q_A = Σ listed coeff² for orthonormal MOs, up to AOs outside every site
			// (none once the sites cover the sidecar). listed can exceed ps/100 only by
			// rounding in the document; the remainder is clamped at zero.
			located := math.Min(listed, ps)
			cov.Located += located
			for k, s := range sites {
				spec.Lines = append(spec.Lines, line(q[k]*located/listed, HoleName1(s.Name), []string{s.Name}))
			}
			if rest := ps - located; rest > 0 {
				spec.Lines = append(spec.Lines, line(rest, UnresolvedChannel, nil))
			}
		}
	}
	if cov.States == 0 {
		return nil, cov, fmt.Errorf("no SIP state with a positive pole strength")
	}
	return spec, cov, nil
}

// SIPOptions configures BuildSIP. The fields populate Meta; single ionization
// has no decay-channel thresholds, sites, or singlet:triplet ratio.
type SIPOptions struct {
	Molecule    string
	Basis       string
	PointGroup  string
	SourceFiles []string
}

// BuildSIP flattens single-ionization sectors into a Spectrum decomposed per
// occupied molecular orbital, reusing the same JSON schema as BuildDIP so the
// plotting layer needs no special case.
//
// One Line is emitted per (state, orbital): the state's ionization energy with
// that orbital's squared one-hole amplitude (Coeff²) as the intensity, and the
// orbital label ("MO 3 (sym 1)") as the channel. Summed over a state's orbitals
// these intensities recover its spectroscopic factor (ps/100). orbSym is the
// per-orbital symmetry label (1-based MO index into a 0-based slice); a missing
// entry falls back to sym 0.
func BuildSIP(secs []analyze.SIPSector, orbSym []int, opts SIPOptions) (*Spectrum, error) {
	var nStates int
	for _, sec := range secs {
		nStates += len(sec.States)
	}
	if nStates == 0 {
		return nil, fmt.Errorf("no states to build")
	}

	symOf := func(orbital int) int {
		if i := orbital - 1; i >= 0 && i < len(orbSym) {
			return orbSym[i]
		}
		return 0
	}

	spec := &Spectrum{
		Meta: Meta{
			Kind:        "sip",
			Molecule:    opts.Molecule,
			Basis:       opts.Basis,
			PointGroup:  opts.PointGroup,
			Irreps:      sipIrrepLabels(secs),
			EnergyUnit:  "eV",
			SourceFiles: opts.SourceFiles,
		},
	}

	// Canonical channels: every orbital that occurs in a main-space overlap,
	// ordered by MO index.
	seen := map[int]bool{}
	var orbs []int
	for _, sec := range secs {
		for i := range sec.States {
			for _, w := range sec.States[i].Main {
				if !seen[w.Orbital] {
					seen[w.Orbital] = true
					orbs = append(orbs, w.Orbital)
				}
			}
		}
	}
	sort.Ints(orbs)
	for _, o := range orbs {
		spec.Channels = append(spec.Channels, orbLabel(o, symOf(o)))
	}

	for _, sec := range secs {
		for i := range sec.States {
			s := &sec.States[i]
			ref := fmt.Sprintf("irrep%d/s%d/#%d", sec.Irrep, sec.Spin, s.Index)
			for _, w := range s.Main {
				spec.Lines = append(spec.Lines, Line{
					Energy:    s.EnergyEV,
					Intensity: w.Coeff * w.Coeff,
					Channel:   orbLabel(w.Orbital, symOf(w.Orbital)),
					Spin:      sec.Spin,
					Irrep:     sec.Irrep,
					StateRef:  ref,
					PSPercent: s.PSPercent,
				})
			}
		}
	}
	return spec, nil
}

// BareOptions populates the Meta of a bare-eigenvalue spectrum (BuildBareDIP /
// BuildBareSIP). It carries only run-level annotations; the bare spectrum has no
// decay-channel thresholds, sites, initial site, or singlet:triplet ratio.
type BareOptions struct {
	Molecule    string
	Basis       string
	PointGroup  string
	SourceFiles []string
}

// bareChannel is the single channel label a bare-eigenvalue spectrum uses: every
// state is one stick on this one channel.
const bareChannel = "states"

// bareState is the minimal per-state information a bare spectrum needs — the same
// fields DIP and SIP states share, so the two sector types feed one core.
type bareState struct {
	EnergyEV, PSPercent float64
	Spin, Irrep, Index  int
}

// BuildBareDIP flattens solved DIP sectors into a bare-eigenvalue stick spectrum:
// one Line per state, energy = EnergyEV, intensity = PSPercent/100, all on a single
// "states" channel. Unlike BuildDIP it needs no MO sidecar or decay-channel
// classification, so it turns the plain eigenvalue document into a plottable
// Spectrum (same schema the renderer consumes).
func BuildBareDIP(secs []analyze.Sector, opts BareOptions) *Spectrum {
	var states []bareState
	for _, sec := range secs {
		for i := range sec.States {
			s := &sec.States[i]
			states = append(states, bareState{
				EnergyEV: s.EnergyEV, PSPercent: s.PSPercent,
				Spin: sec.Spin, Irrep: sec.Irrep, Index: s.Index,
			})
		}
	}
	return buildBare(states, "dip", dipIrrepLabels(secs), opts)
}

// BuildBareSIP is the single-ionization counterpart of BuildBareDIP: one Line per
// SIP state, decomposed by nothing (no per-orbital split, unlike BuildSIP).
func BuildBareSIP(secs []analyze.SIPSector, opts BareOptions) *Spectrum {
	var states []bareState
	for _, sec := range secs {
		for i := range sec.States {
			s := &sec.States[i]
			states = append(states, bareState{
				EnergyEV: s.EnergyEV, PSPercent: s.PSPercent,
				Spin: sec.Spin, Irrep: sec.Irrep, Index: s.Index,
			})
		}
	}
	return buildBare(states, "sip", sipIrrepLabels(secs), opts)
}

// buildBare is the shared core: it emits one stick per flattened state on the single
// bareChannel, mirroring the StateRef format and fraction intensity of BuildDIP /
// BuildSIP so the bare spectrum plots identically as a one-channel curve.
func buildBare(states []bareState, kind string, irreps []string, opts BareOptions) *Spectrum {
	spec := &Spectrum{
		Meta: Meta{
			Kind:        kind,
			Molecule:    opts.Molecule,
			Basis:       opts.Basis,
			PointGroup:  opts.PointGroup,
			Irreps:      irreps,
			EnergyUnit:  "eV",
			SourceFiles: opts.SourceFiles,
		},
		Channels: []string{bareChannel},
	}
	for _, s := range states {
		spec.Lines = append(spec.Lines, Line{
			Energy:    s.EnergyEV,
			Intensity: s.PSPercent / 100,
			Channel:   bareChannel,
			Spin:      s.Spin,
			Irrep:     s.Irrep,
			StateRef:  fmt.Sprintf("irrep%d/s%d/#%d", s.Irrep, s.Spin, s.Index),
			PSPercent: s.PSPercent,
		})
	}
	return spec
}

// orbLabel names an orbital channel, e.g. "MO 3 (sym 1)".
func orbLabel(orbital, sym int) string {
	return fmt.Sprintf("MO %d (sym %d)", orbital, sym)
}

// dipIrrepLabels returns the sorted distinct irrep numbers across the DIP
// sectors, as strings.
func dipIrrepLabels(secs []analyze.Sector) []string {
	seen := map[int]bool{}
	for _, sec := range secs {
		seen[sec.Irrep] = true
	}
	return sortedLabels(seen)
}

// sipIrrepLabels returns the sorted distinct irrep numbers across the SIP
// sectors, as strings.
func sipIrrepLabels(secs []analyze.SIPSector) []string {
	seen := map[int]bool{}
	for _, sec := range secs {
		seen[sec.Irrep] = true
	}
	return sortedLabels(seen)
}

func sortedLabels(seen map[int]bool) []string {
	nums := make([]int, 0, len(seen))
	for n := range seen {
		nums = append(nums, n)
	}
	sort.Ints(nums)
	labels := make([]string, len(nums))
	for i, n := range nums {
		labels[i] = strconv.Itoa(n)
	}
	return labels
}
