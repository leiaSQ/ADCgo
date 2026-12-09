// Package spectrum flattens parsed-and-classified states into the JSON stick
// spectrum that is the Go<->Python/MATLAB contract (decay_analyzer_sketch.md §6).
//
// One Line is emitted per (state, channel): the state's energy with that
// channel's two-hole population as the intensity. Energies stay un-convoluted
// (sticks) and intensities are the raw per-channel weights — Gaussian
// broadening and the singlet:triplet height weighting are deliberately left to
// the plotting layer, which reads singlet_triplet_ratio from the meta block.
package render

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/leiaSQ/ADCgo/internal/adcanalysis/classify"
	"github.com/leiaSQ/ADCgo/internal/adcanalysis/model"
)

// Ionization records the initial core-ionized site(s) (and optionally the
// specific orbital, e.g. "1s") that channels are defined relative to. Atom is the
// site, or the comma-joined list when there are several; Atoms lists them
// individually and is set only then, so a single-site document is unchanged.
type Ionization struct {
	Atom    string   `json:"atom"`
	Atoms   []string `json:"atoms,omitempty"`
	Orbital string   `json:"orbital,omitempty"`
}

// newIonization records the resolved initial sites in the Meta header.
func newIonization(initials []string, orbital string) Ionization {
	ion := Ionization{Atom: strings.Join(initials, ","), Orbital: orbital}
	if len(initials) > 1 {
		ion.Atoms = initials
	}
	return ion
}

// Meta is the run-level header of the spectrum (schema §6). Fields that were
// not supplied are omitted rather than emitted blank.
type Meta struct {
	Kind                string     `json:"kind,omitempty"` // "dip" or "sip"
	Molecule            string     `json:"molecule,omitempty"`
	Basis               string     `json:"basis,omitempty"`
	PointGroup          string     `json:"point_group,omitempty"`
	InitialIonization   Ionization `json:"initial_ionization"`
	Irreps              []string   `json:"irreps"`
	EnergyUnit          string     `json:"energy_unit"`
	SingletTripletRatio float64    `json:"singlet_triplet_ratio"`
	SourceFiles         []string   `json:"source_files"`
}

// Line is one (state, channel) stick.
type Line struct {
	Energy    float64 `json:"energy"`
	Intensity float64 `json:"intensity"`
	Channel   string  `json:"channel"`
	Spin      int     `json:"spin"`
	Irrep     int     `json:"irrep"`
	StateRef  string  `json:"state_ref"`
	PSPercent float64 `json:"ps_percent"`
}

// Spectrum is the full JSON document.
type Spectrum struct {
	Meta     Meta     `json:"meta"`
	Channels []string `json:"channels"`
	Lines    []Line   `json:"lines"`
}

// DIPOptions configures a BuildDIP. Classify carries the channel thresholds; the
// remaining fields populate Meta. SingletTripletRatio is recorded for the
// plotting layer only — intensities are never pre-weighted by it here.
type DIPOptions struct {
	// InitialAtom names the initial ionization site(s): one site, a comma list
	// ("A,B"), or classify.AllInitialSites. Several sites each get a 1/N share of
	// every state (see classify.ClassifyAll).
	InitialAtom         string
	InitialOrbital      string
	Classify            classify.Options
	SingletTripletRatio float64
	Molecule            string
	Basis               string
	PointGroup          string
	SourceFiles         []string
}

// BuildDIP classifies every state in every parsed file against the initial
// site(s) and flattens the result into a Spectrum. Each state's popana row is first
// folded into the user-defined sites (classify.Regroup) before classification.
// States with no joined population row are skipped (they carry no two-hole
// weight to route) and their count is returned so callers can warn.
//
// sites is the decay-unit grouping of the popana columns (each column its own
// site by default); it fixes the canonical channel ordering and must contain
// every site opts.InitialAtom names.
func BuildDIP(files []*model.OutFile, sites []model.Site, opts DIPOptions) (spec *Spectrum, skipped int, err error) {
	initials, err := classify.ResolveInitialSites(opts.InitialAtom, sites)
	if err != nil {
		return nil, 0, err
	}

	spec = &Spectrum{
		Meta: Meta{
			Kind:                "dip",
			Molecule:            opts.Molecule,
			Basis:               opts.Basis,
			PointGroup:          opts.PointGroup,
			InitialIonization:   newIonization(initials, opts.InitialOrbital),
			Irreps:              irrepLabels(files),
			EnergyUnit:          "eV",
			SingletTripletRatio: opts.SingletTripletRatio,
			SourceFiles:         opts.SourceFiles,
		},
		Channels: classify.CanonicalChannels(initials, sites),
	}

	passive := classify.PassiveSet(sites)
	for _, f := range files {
		for i := range f.States {
			s := &f.States[i]
			if s.Pop == nil {
				skipped++
				continue
			}
			ref := fmt.Sprintf("irrep%d/s%d/#%d", s.Irrep, s.Spin, s.Index)
			row := classify.Regroup(classify.Discount(*s.Pop, passive), sites)
			for _, ch := range classify.ClassifyAll(initials, sites, row, opts.Classify) {
				spec.Lines = append(spec.Lines, Line{
					Energy:    s.EnergyEV,
					Intensity: ch.Weight,
					Channel:   ch.Name,
					Spin:      s.Spin,
					Irrep:     s.Irrep,
					StateRef:  ref,
					PSPercent: s.PSPercent,
				})
			}
		}
	}
	return spec, skipped, nil
}

// irrepLabels returns the sorted distinct irrep numbers present, as strings.
// (Mapping to point-group symbols like "a1" needs the &symmetry assignment,
// which v1 does not parse; the numbers are stable and unambiguous meanwhile.)
func irrepLabels(files []*model.OutFile) []string {
	seen := map[int]bool{}
	for _, f := range files {
		for _, s := range f.States {
			seen[s.Irrep] = true
		}
	}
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
