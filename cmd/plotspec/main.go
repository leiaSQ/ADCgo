// Command plotspec renders an ADCanalysis spectrum JSON into a PNG using Gonum
// Plot. It reads the schema written by cmd/ADCanalysis (decay_analyzer_sketch.md
// §6), Gaussian-broadens each channel's sticks onto a shared energy grid, and
// overlays one curve per channel.
//
// Broadening and (optional) singlet:triplet weighting live here, not in the Go
// analyzer, so they can be re-tuned without re-running the pipeline.
//
// An optional experimental/reference spectrum (-exp) in the same JSON schema is
// overlaid as dotted lines, drawn in the same per-channel colours as the theory
// curves so each measured channel sits directly on top of its calculated
// counterpart. Reference rates already embed the true singlet:triplet intensity
// ratio, so -spin-weight is applied only to the theoretical sticks, never to the
// experimental overlay (that would double-count the multiplicity weighting).
//
// Usage:
//
//	plotspec -in spec.json -out spectrum.png
//	plotspec -in spec.json -out spectrum.png -fwhm 1.2 -spin-weight
//	plotspec -in spec.json -exp h2o_auger_experimental.json -out spectrum.png
//	plotspec -in spec.json -out spectrum.png -xrange 30-100
//	plotspec -in sip.json  -out sip.png            # SIP: one curve per orbital
//	plotspec -mode tdm -in tdm.json -out tdm.png -stick -overlay-broadened -stick-height 0.6
//	plotspec -mode stack -stack-manifest sip_manifest.json -stack-dir specs -stack-group 1 -out conformers.pdf
//
// The same renderer handles DIP, SIP and TDM JSON (meta.kind): SIP channels are
// orbitals, and the axis/title switch to single-ionization wording.
//
// -stick draws one bar per state instead of the broadened curves; adding
// -overlay-broadened draws the curves on top of the sticks as well, and
// -stick-height scales the sticks (sticks and curves are normalised separately,
// so -stick-height 0.6 keeps the bars under the envelope). Both work in every
// single-spectrum mode (spectrum/SIP/DIP/tdm) as well as in panel mode.
//
// The Y axis defaults to relative intensity (tallest displayed peak = 1); pass
// -absolute to plot the raw broadened intensity instead.
//
// -mode stack is the exception to all of the above: it plots one broadened
// envelope per *conformer* rather than per channel, each on a baseline set by
// that conformer's relative energy, so a whole structure search reads as one
// figure. See stack.go.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"image/color"
	"image/png"
	"io"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/text"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
	"gonum.org/v1/plot/vg/vgpdf"
	"gonum.org/v1/plot/vg/vgsvg"

	ees "github.com/leiaSQ/ADCgo/internal/adcanalysis/render"
)

// specLine is one (state, channel) stick. Extra JSON fields the analyzer or a
// reference file may carry (kinetic_energy, config, relative_intensity, ...) are
// ignored on unmarshal.
type specLine struct {
	Energy    float64 `json:"energy"`
	Intensity float64 `json:"intensity"`
	Channel   string  `json:"channel"`
	Spin      int     `json:"spin"`
	Irrep     int     `json:"irrep"`
	StateRef  string  `json:"state_ref"`
	// Sites is set in a hole-resolved spectrum (adcgo -holes): the site of each hole,
	// one for a SIP state, two for a DIP final state. -directional reads it.
	Sites []string `json:"sites"`
}

// spectrum mirrors the subset of the JSON schema this script needs.
type spectrum struct {
	Meta struct {
		Kind                string                `json:"kind"`
		Molecule            string                `json:"molecule"`
		InitialIonization   struct{ Atom string } `json:"initial_ionization"`
		EnergyUnit          string                `json:"energy_unit"`
		SingletTripletRatio float64               `json:"singlet_triplet_ratio"`
	} `json:"meta"`
	Channels []string   `json:"channels"`
	Lines    []specLine `json:"lines"`
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "plotspec:", err)
		os.Exit(1)
	}
}

func run() error {
	var (
		mode         = flag.String("mode", "spectrum", "plot mode: \"spectrum\" (single DIP/SIP JSON via -in), \"tdm\" (transition-dipole spectrum from an adcgo -tdm JSON via -in), \"ees\" (electron-emission spectrum from -sip + -dip), \"panel\" (SIP/DIP sticks plus the electron spectrum; with -ref-sip/-ref-dip panel (c) decomposes into Meitner-Auger vs ICD), \"stack\" (energy-offset waterfall of several conformers' spectra), or \"ees-diff\" (one electron-emission spectrum minus a scaled reference one, e.g. dimer - 2x monomer)")
		sipPath      = flag.String("sip", "", "ees mode: single-ionization spectrum JSON (S_in)")
		refSIP       = flag.String("ref-sip", "", "ees-diff and panel modes: the REFERENCE system's single-ionization spectrum JSON (e.g. the counterpoise monomer). In panel mode, setting this and -ref-dip turns panel (c) into the mechanism decomposition: the scaled non-interacting background as stacked Meitner-Auger (one-site) and ICD (two-site) bands, with the system drawn over them")
		refDIP       = flag.String("ref-dip", "", "ees-diff and panel modes: the REFERENCE system's double-ionization spectrum JSON")
		refScale     = flag.Float64("ref-scale", 2, "ees-diff and panel modes: multiplier on the reference electron spectrum before subtraction; 2 for a homodimer against one monomer")
		refLabel     = flag.String("ref-label", "", "ees-diff mode: legend label for the scaled reference; default \"<scale>x reference\"")
		dataPath     = flag.String("data", "", "ees-diff mode: also write the three curves (eps, system, scaled reference, difference) as TSV to this path. In panel mode with -ref-sip/-ref-dip, writes panel (c) as eps, system, Meitner-Auger, ICD, reference total, difference")
		refTwoSite   = flag.Bool("ref-twosite", false, "ees-diff mode: complete the non-interacting reference with the TWO-SITE final states (one hole per monomer), built by self-convolving -ref-sip. Without it the reference has only one-site channels and the residual conflates the missing two-site family with real interaction effects")
		twoSiteW     = flag.Float64("twosite-weight", 0.5, "ees-diff mode: weight of the two-site term relative to ONE monomer's DIP; 0.5 is the non-interacting state count, and keeps -ref-scale 2 correct (see runEESDiff)")
		twoSiteShift = flag.Float64("twosite-shift", 0, "ees-diff mode: energy added to each two-site final state (eV), the hole-hole Coulomb repulsion e^2/R. 0 is the strict R->inf limit; ~14.4/R(Angstrom) eV is the point-charge estimate, i.e. ~4.2 eV at naphthalene-dimer contact")
		dipPath      = flag.String("dip", "", "ees mode: double-ionization spectrum JSON (S_fin)")
		fwhmSIP      = flag.Float64("fwhm-sip", 0, "ees mode: Gaussian FWHM (eV) for the SIP envelope; 0 = use -fwhm")
		fwhmDIP      = flag.Float64("fwhm-dip", 0, "ees mode: Gaussian FWHM (eV) for the DIP envelope; 0 = use -fwhm")
		fwhmEES      = flag.Float64("fwhm-ees", 0, "ees/panel mode: Gaussian FWHM (eV) for both envelopes inside the EES convolution, decoupling it from the panel (a)/(b) overlays; 0 = use -fwhm-sip/-fwhm-dip")
		finChans     = flag.String("fin-channels", "", "ees mode: restrict the final (numerator) DIP channels, comma-separated names or prefixes (e.g. \"ICD\"); empty = all. N(E) always uses all channels")
		inPath       = flag.String("in", "spec.json", "input spectrum JSON (from ADCanalysis)")
		expPath      = flag.String("exp", "", "optional experimental/reference spectrum JSON (same schema); overlaid as dotted lines")
		expScale     = flag.Float64("exp-scale", 0, "scale factor for the experimental overlay; 0 = auto (match its tallest peak to the theory's)")
		expLabel     = flag.String("exp-label", "exp", "legend tag for the -exp overlay, appended in brackets to each channel name (e.g. \"theADCcode\" when the overlay is a reference calculation rather than a measurement)")
		total        = flag.String("total", "", "collapse every channel of -in into a single series with this name (the total spectrum, decay-channel decomposition dropped)")
		expTotal     = flag.String("exp-total", "", "collapse every channel of -exp into a single series with this name; the name is then used verbatim in the legend, without the -exp-label tag")
		outPath      = flag.String("out", "spectrum.png", "output image (.png/.svg/.pdf by extension)")
		fwhm         = flag.Float64("fwhm", 1, "Gaussian FWHM for broadening, in eV")
		points       = flag.Int("points", 1000, "number of points on the energy grid")
		pad          = flag.Float64("pad", 5.0, "energy padding (eV) added on each side of the data range")
		xRange       = flag.String("xrange", "", "override X-axis range, e.g. \"30-100\" (eV); default is data range ± pad")
		absolute     = flag.Bool("absolute", false, "plot absolute broadened intensity instead of relative (tallest peak = 1)")
		spinWeight   = flag.Bool("spin-weight", false, "weight singlet sticks by meta.singlet_triplet_ratio (triplet = 1); theory only, never applied to -exp")
		width        = flag.Float64("width", 8, "figure width in inches")
		height       = flag.Float64("height", 5, "figure height in inches")
		dpi          = flag.Int("dpi", 192, "resolution for raster output (PNG); ignored for SVG/PDF")
		stick        = flag.Bool("stick", false, "plot sticks instead of curve (default is false)")
		colorblind   = flag.Bool("colorblind", false, "use the Okabe–Ito colour-blind-safe palette")
		xRangeAB     = flag.String("xrange-ab", "0-40", "panel mode: shared X window (eV) for panels (a) SIP and (b) DIP")
		xRangeC      = flag.String("xrange-c", "0-14", "panel mode: X window (eV) for panel (c) electron-emission spectrum")
		sipGroups    = multiFlag{}
		sipGroupI    bool
		overlay      = flag.Bool("overlay-broadened", false, "overlay the Gaussian-broadened curves on the -stick spectrum (spectrum/tdm mode: one curve per channel; panel mode: one total envelope on the (a)/(b) sticks)")
		stickHeight  = flag.Float64("stick-height", 1, "scale factor for the normalised stick heights (the broadened curves stay at 1); use <1 so the sticks sit below the -overlay-broadened curve")

		// stack mode: the energy-offset waterfall (see stack.go).
		stackEntries   = multiFlag{}
		stackManifest  = flag.String("stack-manifest", "", "stack mode: run manifest JSON mapping each run name to its metadata; one trace per run whose spectrum exists")
		stackDir       = flag.String("stack-dir", "", "stack mode: directory holding the per-run spectrum JSONs (default: the manifest's directory)")
		stackSuffix    = flag.String("stack-suffix", ".sip.json", "stack mode: spectrum filename suffix appended to each manifest run name")
		stackEnergyKey = flag.String("stack-energy-key", "relaxed_energy", "stack mode: manifest field holding each run's total energy")
		stackGroupKey  = flag.String("stack-group-key", "n_waters", "stack mode: manifest field used by -stack-group to select a subset")
		stackGroup     = flag.String("stack-group", "", "stack mode: plot only runs whose -stack-group-key equals this value (e.g. \"1\" for one hydration level); empty = all")
		manifestUnit   = flag.String("manifest-unit", "hartree", "stack mode: unit of the manifest energies (hartree|ev|kcal|kj)")
		offsetUnit     = flag.String("offset-unit", "kcal", "stack mode: unit for the plotted energy offsets (hartree|ev|kcal|kj)")
		stackNorm      = flag.String("stack-norm", "each", "stack mode: normalise \"each\" trace to its own maximum (shape comparison) or to a \"common\" scale (also shows relative yield)")
		stackScale     = flag.Float64("stack-trace-scale", 2, "stack mode: trace height, in units of the mean baseline spacing; >1 lets neighbouring traces overlap")
		stackMinSep    = flag.Float64("stack-min-sep", 0.12, "stack mode: minimum baseline separation, as a fraction of the mean spacing, so isoenergetic basins do not draw on top of one another")
		stackDedupTol  = flag.Float64("stack-dedup", 0, "stack mode: fold traces whose normalised curves agree to within this tolerance into one representative (0 = keep every basin)")
		stackGeomSuf   = flag.String("stack-geom-suffix", ".zmat", "stack mode: geometry filename suffix, looked for beside each spectrum (a GAMESS-UK Z-matrix or an XYZ); empty disables the structure insets")
		stackInsetH    = flag.Float64("stack-inset-height", 0.5, "stack mode: structure-inset height, in units of the trace amplitude")
		stackInsetY    = flag.Float64("stack-inset-lift", 0.05, "stack mode: height of the inset's bottom edge above its trace's baseline, in units of the trace amplitude")
		stackInset     = flag.Float64("stack-inset", 0.2, "stack mode: structure-inset width as a fraction of the energy axis; 0 draws no insets")
		stackTitle     = flag.String("stack-title", "Conformer-resolved single-ionization spectra", "stack mode: figure title")
	)
	directional := flag.Bool("directional", false, "panel mode: split panel (c) by the DIRECTION of each decay, with separate keys for panels (b) and (c). Needs hole-resolved spectra (`adcgo -holes`) for both -sip and -dip: the initial vacancy's site comes from each SIP state's own hole (A^-1), the final holes from the DIP state (A^-2, A^-1 B^-1), and the pair names the channel -- Meitner-Auger@A, ICD:A->B, ETMD(2):A->B, ETMD(3)@A. Without it hole-resolved spectra give the mechanisms summed over directions (Meitner-Auger, ICD, ETMD(2), ETMD(3)) in both panels. Either way panel (b) divides each DIP stick among the mechanisms by where the vacancies that feed it sit")
	dipFamily := flag.Bool("dip-family", false, "panel mode: collapse the DIP decay channels onto their family -- Meitner-Auger, ICD, ETMD -- for panels (b)/(c) and the shared key. `adcgo -convert -dip -spectrum -mo` classifies per atom pair, which on anything larger than a dimer of small molecules means dozens of channels and a key that buries the figure; this keeps the mechanism and three canonical hues")
	panelSym := flag.Bool("panel-sym", false, "panel mode: group panels (a) and (b) by SYMMETRY -- the SIP sticks by irrep, the DIP sticks by spin multiplicity and irrep -- instead of by the channel labels carried in the spectrum. Reads each line's irrep/spin fields, so it works on a -bare spectrum that has no decay-channel decomposition at all (every stick sits in one \"states\" channel)")
	irrepLabels := flag.String("irrep-labels", "", "panel mode with -panel-sym: comma-separated irrep names in irrep order, e.g. \"A,B\" for C2. Default is \"irrep N\" -- a spectrum JSON does not record the point group, so Mulliken labels cannot be inferred from it")
	flag.Var(&stackEntries, "stack", "stack mode: add one trace as LABEL=PATH[@OFFSET], the offset in -offset-unit (repeatable); combines with -stack-manifest")
	flag.Var(sipGroupFlag{specs: &sipGroups, interactive: &sipGroupI}, "sip-group", "panel mode: group panel (a) MOs. Bare \"-sip-group\" opens an interactive dialogue listing every MO; or pass a spec \"-sip-group=core=1,2\" (MO numbers, or symN for a whole symmetry), append #RRGGBB to the label for a custom colour, e.g. \"-sip-group=core#e41a1c=1,2\" (repeatable)")
	flag.Parse()

	// -colorblind applies to every mode: swap the palette before any plotting.
	if *colorblind {
		activePalette = okabeItoColors
	}

	if *directional && *mode != "panel" {
		return fmt.Errorf("-directional applies to -mode panel only")
	}
	switch *mode {
	case "ees-diff":
		return runEESDiff(eesDiffParams{
			base: eesParams{
				sip: *sipPath, dip: *dipPath, out: *outPath,
				fwhm: *fwhm, fwhmSIP: *fwhmSIP, fwhmDIP: *fwhmDIP, fwhmEES: *fwhmEES,
				finChannels: *finChans, points: *points, pad: *pad, xRange: *xRange,
				absolute: *absolute, spinWeight: *spinWeight,
				width: *width, height: *height, dpi: *dpi, stick: *stick,
			},
			refSIP: *refSIP, refDIP: *refDIP, scale: *refScale,
			refLabel: *refLabel, dataOut: *dataPath,
			twoSite: *refTwoSite, twoSiteWeight: *twoSiteW, twoSiteShift: *twoSiteShift,
		})
	case "ees":
		return runEES(eesParams{
			sip: *sipPath, dip: *dipPath, out: *outPath,
			fwhm: *fwhm, fwhmSIP: *fwhmSIP, fwhmDIP: *fwhmDIP, fwhmEES: *fwhmEES,
			finChannels: *finChans, points: *points, pad: *pad, xRange: *xRange,
			absolute: *absolute, spinWeight: *spinWeight,
			width: *width, height: *height, dpi: *dpi, stick: *stick,
		})
	case "stack":
		return runStack(stackParams{
			entries: stackEntries, manifest: *stackManifest, specDir: *stackDir,
			specSuffix: *stackSuffix, energyKey: *stackEnergyKey,
			groupKey: *stackGroupKey, group: *stackGroup,
			manifestUnit: *manifestUnit, offsetUnit: *offsetUnit,
			out: *outPath, title: *stackTitle,
			fwhm: *fwhm, points: *points, pad: *pad, xRange: *xRange,
			norm: *stackNorm, traceScale: *stackScale, minSep: *stackMinSep,
			dedup:      *stackDedupTol,
			geomSuffix: *stackGeomSuf, insetWidth: *stackInset,
			insetHeight: *stackInsetH, insetLift: *stackInsetY,
			width: *width, height: *height, dpi: *dpi,
		})
	case "panel":
		return runPanel(panelParams{
			sip: *sipPath, dip: *dipPath, out: *outPath,
			fwhm: *fwhm, fwhmSIP: *fwhmSIP, fwhmDIP: *fwhmDIP, fwhmEES: *fwhmEES,
			finChannels: *finChans, points: *points, pad: *pad,
			xRangeAB: *xRangeAB, xRangeC: *xRangeC,
			sipGroups: sipGroups, sipGroupI: sipGroupI, overlay: *overlay, stickHeight: *stickHeight,
			absolute: *absolute, spinWeight: *spinWeight,
			width: *width, height: *height, dpi: *dpi,
			refSIP: *refSIP, refDIP: *refDIP, refScale: *refScale,
			twoSiteWeight: *twoSiteW, twoSiteShift: *twoSiteShift,
			dataOut:  *dataPath,
			panelSym: *panelSym, irrepLabels: *irrepLabels, dipFamily: *dipFamily,
			directional: *directional,
		})
	case "spectrum":
		// fall through to the single-spectrum renderer below
	case "tdm":
		// fall through: the transition-dipole document is flattened into the same
		// (energy, intensity, channel) spectrum below, then rendered identically.
	default:
		return fmt.Errorf("-mode must be \"spectrum\", \"tdm\", \"ees\", \"ees-diff\", \"panel\" or \"stack\", got %q", *mode)
	}

	var spec *spectrum
	var err error
	if *mode == "tdm" {
		spec, err = readTDM(*inPath)
	} else {
		spec, err = readSpectrum(*inPath)
	}
	if err != nil {
		return err
	}
	if len(spec.Lines) == 0 {
		return fmt.Errorf("%s contains no lines", *inPath)
	}

	// Optional experimental/reference overlay.
	var exp *spectrum
	if *expPath != "" {
		exp, err = readSpectrum(*expPath)
		if err != nil {
			return err
		}
		if len(exp.Lines) == 0 {
			return fmt.Errorf("%s contains no lines", *expPath)
		}
	}

	// -total/-exp-total: one series per spectrum instead of one per channel.
	if *total != "" {
		collapseChannels(spec, *total)
	}
	if *expTotal != "" && exp != nil {
		collapseChannels(exp, *expTotal)
	}

	// sigma from FWHM: FWHM = 2*sqrt(2 ln2) * sigma.
	sigma := *fwhm / (2 * math.Sqrt(2*math.Ln2))
	if sigma <= 0 {
		return fmt.Errorf("fwhm must be > 0")
	}

	// Energy grid spanning all sticks (theory + overlay) plus padding, so the
	// overlay is never clipped when it extends past the theory range. An
	// explicit -xrange overrides this and fixes the grid (and axis) to the
	// requested window instead.
	lo, hi := spec.Lines[0].Energy, spec.Lines[0].Energy
	if *xRange != "" {
		lo, hi, err = parseRange(*xRange)
		if err != nil {
			return err
		}
	} else {
		expand := func(lines []specLine) {
			for _, l := range lines {
				lo = math.Min(lo, l.Energy)
				hi = math.Max(hi, l.Energy)
			}
		}
		expand(spec.Lines)
		if exp != nil {
			expand(exp.Lines)
		}
		lo -= *pad
		hi += *pad
	}
	grid := make([]float64, *points)
	for i := range grid {
		grid[i] = lo + (hi-lo)*float64(i)/float64(*points-1)
	}

	ratio := spec.Meta.SingletTripletRatio
	if ratio == 0 {
		ratio = 1
	}

	// Channel orders (canonical: meta.channels first, then any extras sorted).
	order := channelOrder(*spec)
	var expOrder []string
	if exp != nil {
		expOrder = channelOrder(*exp)
	}

	// Theory/overlay intensities are Gaussian-broadened curves on the grid, raw
	// sticks (one vertical bar per state) when -stick is set, or both when -stick
	// is combined with -overlay-broadened. Each geometry applies the same optional
	// spin weighting, experimental scaling and relative normalisation, but they are
	// normalised independently (sticks and broadened intensities carry different
	// units), so -stick-height can scale the sticks down under the curves.
	var curves, expCurves map[string][]float64   // curves: broadened
	var sticks, expSticks map[string]plotter.XYs // sticks: one bar per state
	drawSticks := *stick
	drawCurves := !*stick || *overlay

	if drawSticks {
		sticks = stickHeights(spec.Lines, order, *spinWeight, ratio)
		if exp != nil {
			// Measured rates already embed the singlet:triplet ratio, so spin
			// weighting is never applied to the overlay (see package doc).
			expSticks = stickHeights(exp.Lines, expOrder, false, 1)

			// Scale the overlay so it is visually comparable to the theory; a
			// single global factor preserves relative heights within the overlay.
			scale := *expScale
			if scale == 0 {
				tMax, eMax := maxXYIn(sticks, lo, hi), maxXYIn(expSticks, lo, hi)
				if tMax > 0 && eMax > 0 {
					scale = tMax / eMax
				} else {
					scale = 1
				}
			}
			for _, xys := range expSticks {
				for i := range xys {
					xys[i].Y *= scale
				}
			}
			fmt.Fprintf(os.Stderr, "Plotspec: experimental overlay scaled by %.4g\n", scale)
		}

		// Normalise so the tallest displayed stick = 1 (unless -absolute), then
		// apply -stick-height. The overlay shares both factors so its calibrated
		// relative height is kept. Only sticks inside the plotted window count:
		// under -xrange a taller line just outside it would otherwise squash the
		// whole visible spectrum (the broadened curves, evaluated only on the
		// in-window grid, are normalised the same way).
		scale := 1.0
		if !*absolute {
			norm := maxXYIn(sticks, lo, hi)
			if exp != nil {
				if m := maxXYIn(expSticks, lo, hi); m > norm {
					norm = m
				}
			}
			if norm > 0 {
				scale = 1 / norm
			}
		}
		if *stickHeight > 0 {
			scale *= *stickHeight
		}
		if scale != 1 {
			for _, xys := range sticks {
				for i := range xys {
					xys[i].Y *= scale
				}
			}
			for _, xys := range expSticks {
				for i := range xys {
					xys[i].Y *= scale
				}
			}
		}
	}

	if drawCurves {
		// Broaden theory channels (canonical order; any stray channel appended).
		curves = broaden(spec.Lines, order, grid, sigma, *spinWeight, ratio)

		// Broaden the experimental overlay. Spin weighting is deliberately NOT
		// applied: measured rates already contain the real singlet:triplet ratio.
		if exp != nil {
			expCurves = broaden(exp.Lines, expOrder, grid, sigma, false, 1)

			// Scale the overlay so it is visually comparable to the theory (their
			// intensity units differ: populations vs. transition rates). A single
			// global factor preserves the relative heights within the overlay.
			scale := *expScale
			if scale == 0 {
				tMax, eMax := maxCurve(curves), maxCurve(expCurves)
				if tMax > 0 && eMax > 0 {
					scale = tMax / eMax
				} else {
					scale = 1
				}
			}
			for _, ys := range expCurves {
				for i := range ys {
					ys[i] *= scale
				}
			}
			fmt.Fprintf(os.Stderr, "Plotspec: experimental overlay scaled by %.4g\n", scale)
		}

		// Normalise to relative intensity (tallest displayed peak = 1) unless the
		// caller asks for absolute broadened intensity. The overlay shares the same
		// divisor so its calibrated height relative to the theory is preserved.
		if !*absolute {
			norm := maxCurve(curves)
			if exp != nil {
				if m := maxCurve(expCurves); m > norm {
					norm = m
				}
			}
			if norm > 0 {
				for _, ys := range curves {
					for i := range ys {
						ys[i] /= norm
					}
				}
				for _, ys := range expCurves {
					for i := range ys {
						ys[i] /= norm
					}
				}
			}
		}
	}

	// Legend tag for the overlay's channels: "(exp)" by default, or whatever the
	// overlay actually is (-exp-label theADCcode for a reference calculation).
	expTag := ""
	if *expLabel != "" && *expTotal == "" {
		expTag = " (" + *expLabel + ")"
	}

	// Stable colour per channel: theory channels take palette slots in order;
	// any experimental-only channel gets the next free slot. Matching channels
	// (e.g. Meitner-Auger@O in both) thus share a colour — dotted exp over solid theory.
	colorIdx := map[string]int{}
	for i, ch := range order {
		colorIdx[ch] = i
	}
	next := len(order)
	for _, ch := range expOrder {
		if _, ok := colorIdx[ch]; !ok {
			colorIdx[ch] = next
			next++
		}
	}

	// Assemble the plot. SIP is a per-orbital single-ionization (binding-energy)
	// spectrum; DIP is a decay-channel double-ionization spectrum.
	p := plot.New()
	kind := spec.Meta.Kind
	sip := kind == "sip"
	tdm := kind == "tdm"
	unit := spec.Meta.EnergyUnit
	if unit == "" {
		unit = "eV"
	}
	var title string
	switch {
	case tdm:
		title = "Transition-dipole spectrum"
	case sip:
		title = "Single-ionization spectrum"
	default:
		title = "Decay-channel spectrum"
	}
	if spec.Meta.Molecule != "" {
		title = spec.Meta.Molecule + " " + title
	}
	if a := spec.Meta.InitialIonization.Atom; a != "" && !sip && !tdm {
		title += fmt.Sprintf(" (initial: %s)", a)
	}
	p.Title.Text = title
	switch {
	case tdm:
		p.X.Label.Text = "Transition energy (" + unit + ")"
	case sip:
		p.X.Label.Text = "Ionization energy (" + unit + ")"
	default:
		p.X.Label.Text = "Double-ionization energy (" + unit + ")"
	}
	// The transition-dipole intensity is oscillator strength, not a population, so
	// its Y axis is labelled accordingly; every other kind is a generic intensity.
	yQty := "intensity"
	yQtyCap := "Intensity"
	if tdm {
		yQty = "oscillator strength"
		yQtyCap = "Oscillator strength"
	}
	geom := fmt.Sprintf("Gaussian-broadened, FWHM %.2g %s", *fwhm, unit)
	switch {
	case drawSticks && drawCurves:
		geom = fmt.Sprintf("sticks + Gaussian FWHM %.2g %s", *fwhm, unit)
	case drawSticks:
		geom = "sticks"
	}
	if *absolute {
		p.Y.Label.Text = fmt.Sprintf("%s (%s)", yQtyCap, geom)
	} else {
		p.Y.Label.Text = fmt.Sprintf("Relative %s (%s)", yQty, geom)
	}
	p.Legend.Top = true

	if drawSticks {
		// All channels' sticks share one plotter so they can be drawn tallest
		// first: a state shared by several channels has one stick per channel at
		// the same energy and width, and drawing the shortest last keeps it on
		// top so no taller stick of another channel hides it. Theory sticks are
		// solid; the experimental overlay is dashed in the matching colour.
		stem := newStemPlot(vg.Points(2), lo, hi)
		for _, ch := range order {
			col := palette(colorIdx[ch])
			for _, pt := range sticks[ch] {
				stem.sticks = append(stem.sticks, stem3{x: pt.X, y: pt.Y, color: col})
			}
			if len(sticks[ch]) > 0 {
				p.Legend.Add(ch, stemThumb{color: col, width: vg.Points(2)})
			}
		}
		dash := []vg.Length{vg.Points(2), vg.Points(2)}
		for _, ch := range expOrder {
			col := palette(colorIdx[ch])
			for _, pt := range expSticks[ch] {
				stem.sticks = append(stem.sticks, stem3{x: pt.X, y: pt.Y, color: col, dashes: dash})
			}
			if len(expSticks[ch]) > 0 {
				p.Legend.Add(ch+expTag, stemThumb{color: col, width: vg.Points(2), dashes: dash})
			}
		}
		p.Add(stem)
	}

	if drawCurves {
		// Theory curves: solid. When they overlay sticks the channels already have
		// a legend entry, so only the curve-only plot adds one here.
		for _, ch := range order {
			line, err := plotter.NewLine(asXYs(grid, curves[ch]))
			if err != nil {
				return err
			}
			line.Color = palette(colorIdx[ch])
			line.Width = vg.Points(1.5)
			p.Add(line)
			if !drawSticks {
				p.Legend.Add(ch, line)
			}
		}

		// Experimental curves: dotted, same colour as the matching theory channel.
		for _, ch := range expOrder {
			line, err := plotter.NewLine(asXYs(grid, expCurves[ch]))
			if err != nil {
				return err
			}
			line.Color = palette(colorIdx[ch])
			line.Width = vg.Points(1.5)
			line.Dashes = []vg.Length{vg.Points(2), vg.Points(2)}
			p.Add(line)
			if !drawSticks {
				p.Legend.Add(ch+expTag, line)
			}
		}
	}

	// Apply the explicit X window last: p.Add expands the axes to fit every
	// plotter's DataRange, so setting it earlier would be undone (the stick
	// plotter holds all sticks, not just those in range).
	if *xRange != "" {
		p.X.Min, p.X.Max = lo, hi
	}

	if err := savePlot(p, *outPath, *width, *height, *dpi); err != nil {
		return err
	}
	nLines := len(spec.Lines)
	nChans := len(order)
	if exp != nil {
		nLines += len(exp.Lines)
		nChans += len(expOrder)
	}
	fmt.Fprintf(os.Stderr, "plotspec: wrote %s (%d channels, %d sticks)\n",
		*outPath, nChans, nLines)
	return nil
}

// tdmTransition is one radiative transition (emission or cross-emission) of the
// -tdm document written by `adcgo -sip -tdm` (cmd/adcgo/sip_tdm.go). Only the
// fields the spectrum needs are decoded; the rest (mu, rate, indices) are ignored.
type tdmTransition struct {
	OmegaEV float64 `json:"omega_ev"` // photon energy E_init − E_mid, eV
	Osc     float64 `json:"osc"`      // oscillator strength f
}

// tdmPhotChannel is one virtual-orbital channel of a state's Dyson
// photoionization pseudo-spectrum.
type tdmPhotChannel struct {
	OmegaEV float64 `json:"omega_ev"` // photon energy E_state + ε_a, eV
	Osc     float64 `json:"osc"`      // oscillator strength (2/3)·ω·|μ|²
}

type tdmPhotoionization struct {
	Channels []tdmPhotChannel `json:"channels"`
}

// tdmDocument mirrors the subset of cmd/adcgo's SIPTDMDocument that carries
// transition intensities. Unknown fields (sectors, norb, …) are ignored.
type tdmDocument struct {
	Emissions       []tdmTransition      `json:"emissions"`
	CrossEmissions  []tdmTransition      `json:"cross_emissions"`
	Photoionization []tdmPhotoionization `json:"photoionization"`
}

// tdmChannelOrder is the canonical channel ordering for a transition-dipole plot.
var tdmChannelOrder = []string{"emission", "cross-emission", "photoionization"}

// readTDM loads a -tdm document and flattens its transitions into the standard
// (energy, intensity, channel) spectrum so the shared renderer draws it: the
// x-position is the photon energy omega_ev, the height is the oscillator strength
// osc, and the three transition families become the plotted channels. Transitions
// with non-positive oscillator strength are dropped (dipole-forbidden / numerical
// zeros contribute no visible stick).
func readTDM(path string) (*spectrum, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var d tdmDocument
	if err := json.Unmarshal(b, &d); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	s := &spectrum{}
	s.Meta.Kind = "tdm"
	s.Meta.EnergyUnit = "eV"
	add := func(ch string, omega, osc float64) {
		if osc <= 0 {
			return
		}
		s.Lines = append(s.Lines, specLine{Energy: omega, Intensity: osc, Channel: ch})
	}
	for _, e := range d.Emissions {
		add("emission", e.OmegaEV, e.Osc)
	}
	for _, e := range d.CrossEmissions {
		add("cross-emission", e.OmegaEV, e.Osc)
	}
	for _, ph := range d.Photoionization {
		for _, c := range ph.Channels {
			add("photoionization", c.OmegaEV, c.Osc)
		}
	}
	// Emit only the channels actually present, in canonical order, so the legend
	// and colour assignment are deterministic across runs.
	present := map[string]bool{}
	for _, l := range s.Lines {
		present[l.Channel] = true
	}
	for _, ch := range tdmChannelOrder {
		if present[ch] {
			s.Channels = append(s.Channels, ch)
		}
	}
	return s, nil
}

// readSpectrum loads and decodes one spectrum JSON file.
func readSpectrum(path string) (*spectrum, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var s spectrum
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	return &s, nil
}

// savePlot writes p to outPath, rasterizing for .png/.jpg/.jpeg (honouring dpi)
// and using gonum's vector writer (.svg/.pdf) otherwise.
func savePlot(p *plot.Plot, outPath string, width, height float64, dpi int) error {
	w, h := vg.Length(width)*vg.Inch, vg.Length(height)*vg.Inch
	ext := strings.ToLower(outPath)
	if strings.HasSuffix(ext, ".png") || strings.HasSuffix(ext, ".jpg") || strings.HasSuffix(ext, ".jpeg") {
		c := vgimg.NewWith(vgimg.UseDPI(dpi), vgimg.UseWH(w, h))
		p.Draw(draw.New(c))
		f, err := os.Create(outPath)
		if err != nil {
			return fmt.Errorf("create %s: %w", outPath, err)
		}
		defer f.Close()
		if err := png.Encode(f, c.Image()); err != nil {
			return fmt.Errorf("write %s: %w", outPath, err)
		}
		return nil
	}
	if err := p.Save(w, h, outPath); err != nil {
		return fmt.Errorf("save %s: %w", outPath, err)
	}
	return nil
}

// eesParams bundles the flags driving the electron-emission-spectrum mode.
type eesParams struct {
	sip, dip, out                   string
	fwhm, fwhmSIP, fwhmDIP, fwhmEES float64
	finChannels                     string
	points                          int
	pad                             float64
	xRange                          string
	absolute, spinWeight            bool
	width, height                   float64
	dpi                             int
	stick                           bool
}

// runEES builds the electron-emission spectrum σ(ε)=∫ S_in(E) S_fin(E−ε)/N(E) dE
// from a single- and a double-ionization spectrum, then plots it against electron
// kinetic energy. S_in is the broadened SIP envelope; S_fin the broadened DIP
// envelope; N(E) the cumulative *total* DIP envelope (open final population).
// -fin-channels restricts only the numerator so a channel's partial electron
// spectrum stays correctly weighted by the full branching.
func runEES(p eesParams) error {
	if p.sip == "" || p.dip == "" {
		return fmt.Errorf("-mode ees requires both -sip and -dip")
	}
	sipSpec, err := readSpectrum(p.sip)
	if err != nil {
		return err
	}
	dipSpec, err := readSpectrum(p.dip)
	if err != nil {
		return err
	}
	if len(sipSpec.Lines) == 0 {
		return fmt.Errorf("%s contains no lines", p.sip)
	}
	if len(dipSpec.Lines) == 0 {
		return fmt.Errorf("%s contains no lines", p.dip)
	}

	res, err := eesElectronCurve(sipSpec, dipSpec, eesCurveParams{
		fwhm: p.fwhm, fwhmSIP: p.fwhmSIP, fwhmDIP: p.fwhmDIP, fwhmEES: p.fwhmEES,
		finChannels: p.finChannels, points: p.points, pad: p.pad,
		xRange: p.xRange, absolute: p.absolute, spinWeight: p.spinWeight,
	})
	if err != nil {
		return err
	}
	eGrid := res.eGrid
	eLo, eHi := res.eLo, res.eHi
	fwhmSIP, fwhmDIP := res.fwhmSIP, res.fwhmDIP

	plt := plot.New()
	title := "Electron-emission spectrum"
	if sipSpec.Meta.Molecule != "" {
		title = sipSpec.Meta.Molecule + " " + title
	}
	if p.finChannels != "" {
		title += fmt.Sprintf(" (%s)", p.finChannels)
	}
	plt.Title.Text = title
	plt.X.Label.Text = "Emitted electron kinetic energy (eV)"
	if p.absolute {
		plt.Y.Label.Text = "Intensity (envelope convolution)"
	} else {
		plt.Y.Label.Text = "Relative intensity"
	}
	if p.xRange != "" {
		plt.X.Min, plt.X.Max = eLo, eHi
	}
	plt.Legend.Top = true

	// One curve per decay channel, in canonical order, sharing the per-channel
	// palette so a channel keeps the same colour as in the DIP spectrum.
	for i, ch := range res.order {
		line, err := plotter.NewLine(asXYs(eGrid, res.sigmas[ch]))
		if err != nil {
			return err
		}
		line.Color = palette(i)
		line.Width = vg.Points(1.5)
		plt.Add(line)
		plt.Legend.Add(ch, line)
	}

	if err := savePlot(plt, p.out, p.width, p.height, p.dpi); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "plotspec: wrote %s (electron-emission spectrum, %d channels; SIP fwhm %.2g, DIP fwhm %.2g)\n",
		p.out, len(res.order), fwhmSIP, fwhmDIP)
	return nil
}

// eesDiffParams drives -mode ees-diff: one system's electron-emission spectrum minus a scaled
// reference one.
type eesDiffParams struct {
	base           eesParams // the system under study (-sip/-dip) and all the shared knobs
	refSIP, refDIP string
	scale          float64
	refLabel       string
	dataOut        string
	twoSite        bool
	twoSiteWeight  float64
	twoSiteShift   float64
}

// twoSiteLines builds the TWO-SITE double-ionization final states of a homodimer from one monomer's
// single-ionization spectrum: one hole on each monomer.
//
// This is the family a monomer DIP calculation cannot contain, and therefore the reason a plain
// dimer - 2*monomer residual is large whether or not the monomers interact. In the non-interacting
// limit a two-site state is just the two independent ionizations, so its energy is E_i + E_j and, in
// the independent-hole approximation, its weight is the product of the two pole strengths.
//
// ORDERED pairs, each once: "hole in orbital i on A, hole in orbital j on B" and the i<->j swap are
// DIFFERENT physical states, because the sites are distinguishable. Summing over all N^2 ordered
// pairs therefore gives total weight (sum_i s_i)^2, and no 1/2 for double counting.
//
// shift is the hole-hole Coulomb repulsion e^2/R, which the R->inf limit omits but a dimer at
// contact does not: ~14.4/R(Angstrom) eV for two point charges, ~4.2 eV at naphthalene-dimer
// separation. It is a knob and defaults to 0 (the strict non-interacting reference) because the
// point-charge value is an estimate, not a computed quantity.
//
// WHAT THIS IS NOT: an ab-initio two-site DIP spectrum. It is the independent-hole construction, and
// in particular it applies no spin multiplicity -- each spatial two-site configuration supports a
// singlet and a triplet, and which convention matches the dimer's own -spin both counting is a
// modelling choice, left to -twosite-weight rather than guessed at here.
// twoSiteChannel labels the synthetic one-hole-per-monomer final states. Panel mode's
// decomposition keys the ICD family off this exact name, so the two must not drift.
const twoSiteChannel = "two-site"

func twoSiteLines(sip []specLine, weight, shift float64) []specLine {
	out := make([]specLine, 0, len(sip)*len(sip))
	for _, a := range sip {
		if a.Intensity <= 0 {
			continue
		}
		for _, b := range sip {
			if b.Intensity <= 0 {
				continue
			}
			out = append(out, specLine{
				Energy:    a.Energy + b.Energy + shift,
				Intensity: weight * a.Intensity * b.Intensity,
				Channel:   twoSiteChannel,
			})
		}
	}
	return out
}

// runEESDiff plots sigma_sys(eps) - scale * sigma_ref(eps), the Meitner-Auger difference spectrum.
//
// The intended use is a homodimer against its counterpoise monomer at scale = 2: what survives is
// what the dimer does that two isolated monomers cannot.
//
// WHAT THE RESIDUAL ACTUALLY CONTAINS, because it is easy to over-read. For a dimer AB the
// non-interacting double-ionization manifold has THREE families: both holes on A, both holes on B,
// and ONE HOLE ON EACH. A monomer DIP calculation contains only the first kind, so 2*sigma_mono
// reproduces the two one-site families and nothing else. The difference therefore keeps
//
//	(i)  the two-site (one-hole-per-monomer) channels, which are absent from the monomer by
//	     construction -- this is normally the dominant residual and is where intermonomer
//	     Meitner-Auger / ICD-type decay lives, and
//	(ii) genuine interaction effects on the one-site channels: level shifts, splittings, and the
//	     redistribution of intensity.
//
// So a large residual is EXPECTED and is not evidence of interaction on its own. Separating (i)
// from (ii) needs the two-site reference as well, i.e. the self-convolution of the monomer's
// single-ionization spectrum; that is deliberately not done here.
//
// TWO THINGS THIS ENFORCES, both of which would otherwise fail silently:
//
//   - ABSOLUTE intensities. The default relative normalisation rescales each spectrum so its own
//     tallest peak is 1, which makes a factor of 2 meaningless and the subtraction arbitrary. The
//     curves are therefore always computed with absolute = true, whatever -absolute says.
//   - A COMMON eps GRID, via a required -xrange. The electron grid is otherwise derived from each
//     system's own data range, so the two would be sampled at different abscissae and subtracting
//     them element-wise would silently compare unlike points. Pinning the window makes both grids
//     linspace(lo, hi, -points) and the subtraction exact, with no interpolation.
//
// Channels are summed to a total before subtracting. The monomer and dimer do not share an irrep or
// decay-channel decomposition -- ghosting one monomer breaks the C2 that relates the two halves, so
// the fragment has fewer irreps than the dimer -- and matching them up by name would be wrong.
func runEESDiff(p eesDiffParams) error {
	if p.base.sip == "" || p.base.dip == "" {
		return fmt.Errorf("-mode ees-diff requires -sip and -dip (the system under study)")
	}
	if p.refSIP == "" || p.refDIP == "" {
		return fmt.Errorf("-mode ees-diff requires -ref-sip and -ref-dip (the reference system)")
	}
	if p.base.xRange == "" {
		return fmt.Errorf("-mode ees-diff requires -xrange: the two systems would otherwise be " +
			"sampled on different electron-energy grids and the subtraction would compare unlike points")
	}
	if p.scale == 0 {
		return fmt.Errorf("-ref-scale must be non-zero")
	}
	if p.twoSite && p.twoSiteWeight <= 0 {
		return fmt.Errorf("-twosite-weight must be > 0 when -ref-twosite is set (got %g); "+
			"drop -ref-twosite to omit the two-site family entirely", p.twoSiteWeight)
	}

	total := func(sipPath, dipPath, what string, augment bool) ([]float64, []float64, error) {
		sipSpec, err := readSpectrum(sipPath)
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", what, err)
		}
		dipSpec, err := readSpectrum(dipPath)
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", what, err)
		}
		if augment {
			// Complete the non-interacting final-state manifold: one-site (the monomer's own DIP)
			// plus two-site (one hole per monomer, from the monomer SIP self-convolution).
			//
			// WHY THE WEIGHT IS 0.5 AND WHY -ref-scale 2 STILL HOLDS. The exact non-interacting
			// manifold is  S_fin = 2*d_mono + (s (*) s)  -- both holes on A, both on B, one on each.
			// But sigma = integral S_in(E) S_fin_num(E-eps)/N(E) dE has S_fin in the numerator and
			// N(E), the cumulative TOTAL of S_fin, in the denominator, so an overall factor on S_fin
			// CANCELS. Only two things matter: the one-site : two-site RATIO inside S_fin, and the
			// overall scale of S_in. Halving gives  d_mono + 0.5*(s (*) s), which carries the same
			// 2:1 ratio, and leaves S_in as one monomer's -- so the existing -ref-scale 2, which
			// scales sigma linearly through S_in, remains exactly the right factor. The flag
			// semantics are therefore unchanged by -ref-twosite.
			n := len(dipSpec.Lines)
			dipSpec.Lines = append(dipSpec.Lines,
				twoSiteLines(sipSpec.Lines, p.twoSiteWeight, p.twoSiteShift)...)
			fmt.Fprintf(os.Stderr, "plotspec: reference completed with %d two-site final states "+
				"(weight %.3g, shift %.3g eV) alongside %d one-site\n",
				len(dipSpec.Lines)-n, p.twoSiteWeight, p.twoSiteShift, n)
		}
		cp := eesCurveParams{
			fwhm: p.base.fwhm, fwhmSIP: p.base.fwhmSIP, fwhmDIP: p.base.fwhmDIP,
			fwhmEES: p.base.fwhmEES, finChannels: p.base.finChannels,
			points: p.base.points, pad: p.base.pad, xRange: p.base.xRange,
			absolute: true, spinWeight: p.base.spinWeight,
		}
		res, err := eesElectronCurve(sipSpec, dipSpec, cp)
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", what, err)
		}
		sum := make([]float64, len(res.eGrid))
		for _, ch := range res.order {
			for i, v := range res.sigmas[ch] {
				sum[i] += v
			}
		}
		return res.eGrid, sum, nil
	}

	eGrid, sys, err := total(p.base.sip, p.base.dip, "system", false)
	if err != nil {
		return err
	}
	refGrid, ref, err := total(p.refSIP, p.refDIP, "reference", p.twoSite)
	if err != nil {
		return err
	}
	// Belt and braces: -xrange should already have made these identical.
	if len(refGrid) != len(eGrid) {
		return fmt.Errorf("reference grid has %d points, system grid %d", len(refGrid), len(eGrid))
	}
	for i := range eGrid {
		if math.Abs(eGrid[i]-refGrid[i]) > 1e-9 {
			return fmt.Errorf("grids diverge at point %d (%.9g vs %.9g)", i, eGrid[i], refGrid[i])
		}
	}

	scaled := make([]float64, len(ref))
	diff := make([]float64, len(sys))
	for i := range sys {
		scaled[i] = p.scale * ref[i]
		diff[i] = sys[i] - scaled[i]
	}

	label := p.refLabel
	if label == "" {
		label = fmt.Sprintf("%.3gx reference", p.scale)
		if p.twoSite {
			label = fmt.Sprintf("%.3gx reference (1- and 2-site)", p.scale)
		}
	}

	plt := plot.New()
	plt.Title.Text = "Meitner-Auger difference spectrum"
	plt.X.Label.Text = "Emitted electron kinetic energy (eV)"
	plt.Y.Label.Text = "Intensity (envelope convolution)"
	plt.X.Min, plt.X.Max = eGrid[0], eGrid[len(eGrid)-1]
	plt.Legend.Top = true
	for i, c := range []struct {
		name string
		y    []float64
	}{{"system", sys}, {label, scaled}, {"difference", diff}} {
		line, err := plotter.NewLine(asXYs(eGrid, c.y))
		if err != nil {
			return err
		}
		line.Color = palette(i)
		line.Width = vg.Points(1.5)
		plt.Add(line)
		plt.Legend.Add(c.name, line)
	}
	if err := savePlot(plt, p.base.out, p.base.width, p.base.height, p.base.dpi); err != nil {
		return err
	}

	if p.dataOut != "" {
		// %.17g, not a display format: this file exists to be re-analysed, and a float64 printed to
		// fewer digits does not round-trip. An 8-decimal column reintroduced ~1e-8 relative error that
		// the in-memory subtraction did not have, which is exactly the kind of difference this mode is
		// used to look for.
		var b strings.Builder
		fmt.Fprintf(&b, "# eps_eV\tsystem\t%s\tdifference\n", strings.ReplaceAll(label, "\t", " "))
		for i := range eGrid {
			fmt.Fprintf(&b, "%.17g\t%.17g\t%.17g\t%.17g\n", eGrid[i], sys[i], scaled[i], diff[i])
		}
		if err := os.WriteFile(p.dataOut, []byte(b.String()), 0o644); err != nil {
			return fmt.Errorf("write %s: %w", p.dataOut, err)
		}
	}

	// Report the size of the residual relative to the system, so "is this a real difference or
	// roundoff" is answered without opening the plot.
	sumAbs := func(x []float64) float64 {
		t := 0.0
		for _, v := range x {
			t += math.Abs(v)
		}
		return t
	}
	frac := 0.0
	if s := sumAbs(sys); s > 0 {
		frac = sumAbs(diff) / s
	}
	kind := "one-site reference only"
	if p.twoSite {
		kind = "one- and two-site reference"
	}
	fmt.Fprintf(os.Stderr, "plotspec: wrote %s (AM difference, %s, scale %.3g, %d points on "+
		"%.3g-%.3g eV; residual integral |diff|/|system| = %.3f)\n",
		p.base.out, kind, p.scale, len(eGrid), eGrid[0], eGrid[len(eGrid)-1], frac)
	if p.dataOut != "" {
		fmt.Fprintf(os.Stderr, "plotspec: curves written to %s\n", p.dataOut)
	}
	return nil
}

// multiFlag collects a repeatable string flag (e.g. -sip-group used several times).
type multiFlag []string

func (m *multiFlag) String() string { return strings.Join(*m, ", ") }
func (m *multiFlag) Set(s string) error {
	*m = append(*m, s)
	return nil
}

// panelParams bundles the flags driving the three-panel (Kuleff-style) figure.
type panelParams struct {
	sip, dip, out                   string
	fwhm, fwhmSIP, fwhmDIP, fwhmEES float64
	finChannels                     string
	points                          int
	pad                             float64
	xRangeAB, xRangeC               string
	sipGroups                       multiFlag
	sipGroupI                       bool
	overlay                         bool
	stickHeight                     float64
	absolute, spinWeight            bool
	width, height                   float64
	dpi                             int
	// Reference system for panel (c)'s mechanism decomposition. When refSIP and
	// refDIP are both set, panel (c) stops being a single curve and becomes the
	// non-interacting background (Meitner-Auger + ICD) with the system drawn over it.
	refSIP, refDIP              string
	refScale                    float64
	twoSiteWeight, twoSiteShift float64
	dataOut                     string
	panelSym                    bool
	irrepLabels                 string
	dipFamily                   bool
	// directional splits panel (c) by initial-vacancy site (see directionalSigmas) and
	// gives panels (b) and (c) separate keys.
	directional bool
}

// runPanel renders the composite figure: panel (a) SIP sticks (grouped by
// symmetry), panel (b) DIP sticks, and panel (c) the Gaussian-broadened
// electron-emission curve. Panels (a)/(b) are full-width, stacked, and share one
// x-axis with no gap (only (b) is labelled); panel (c) sits below with a gap,
// narrower and horizontally inset, on its own independent axis.
func runPanel(p panelParams) error {
	if p.sip == "" || p.dip == "" {
		return fmt.Errorf("-mode panel requires both -sip and -dip")
	}
	sipSpec, err := readSpectrum(p.sip)
	if err != nil {
		return err
	}
	dipSpec, err := readSpectrum(p.dip)
	if err != nil {
		return err
	}
	if len(sipSpec.Lines) == 0 {
		return fmt.Errorf("%s contains no lines", p.sip)
	}
	if len(dipSpec.Lines) == 0 {
		return fmt.Errorf("%s contains no lines", p.dip)
	}
	if p.directional {
		if p.refSIP != "" || p.refDIP != "" {
			return fmt.Errorf("-directional and -ref-sip/-ref-dip both redefine panel (c); use one")
		}
		if err := checkHoleSites(sipSpec, 1, p.sip); err != nil {
			return err
		}
		if err := checkHoleSites(dipSpec, 2, p.dip); err != nil {
			return err
		}
	}

	// Shared (a)/(b) window.
	abLo, abHi, err := parseRange(p.xRangeAB)
	if err != nil {
		return fmt.Errorf("-xrange-ab: %w", err)
	}
	abGrid := linspace(abLo, abHi, p.points)

	// Resolved FWHMs for the optional broadened overlay (default to -fwhm).
	fwhmSIP, fwhmDIP := p.fwhmSIP, p.fwhmDIP
	if fwhmSIP <= 0 {
		fwhmSIP = p.fwhm
	}
	if fwhmDIP <= 0 {
		fwhmDIP = p.fwhm
	}
	if fwhmSIP <= 0 || fwhmDIP <= 0 {
		return fmt.Errorf("fwhm must be > 0")
	}
	dipRatio := dipSpec.Meta.SingletTripletRatio
	if dipRatio == 0 {
		dipRatio = 1
	}

	// Panel (a): SIP sticks regrouped by symmetry. SIP states are doublets, so
	// singlet:triplet weighting does not apply (ratio 1, spinWeight off).
	// -sip-group (bare) opens an interactive dialogue that lists every MO and
	// lets the user assign them to named groups, appending the chosen specs to
	// any passed non-interactively. Needs a terminal; otherwise it is skipped.
	sipSpecs := p.sipGroups
	if p.sipGroupI {
		if isInteractive(os.Stdin) {
			sipSpecs = append(sipSpecs, promptSIPGrouping(os.Stderr, bufio.NewScanner(os.Stdin), distinctSIPMOs(sipSpec.Lines))...)
		} else {
			fmt.Fprintln(os.Stderr, "plotspec: -sip-group dialogue needs a terminal; skipping (use -sip-group=SPEC instead)")
		}
	}
	groupOrder, moToLabel, symToLabel, sipColors, err := parseSIPGroups(sipSpecs)
	if err != nil {
		return err
	}
	irrepNames := parseIrrepLabels(p.irrepLabels)

	// Panel (a): -panel-sym groups the SIP sticks by irrep instead of by which MO was
	// ionized, so it replaces the -sip-group path rather than layering onto it. It does
	// NOT touch panel (b): the DIP's meaningful decomposition is the DECAY CHANNEL
	// (Meitner-Auger / ICD / ETMD), not the irrep, and colouring (b) by symmetry would both
	// discard that and collide with panel (c)'s mechanism split.
	var aLines []specLine
	var aOrder []string
	if p.panelSym {
		if len(sipSpecs) > 0 {
			fmt.Fprintln(os.Stderr, "plotspec: -panel-sym overrides -sip-group for panel (a)")
		}
		aLines, aOrder = symmetryChannels(sipSpec.Lines, irrepNames)
	} else {
		aLines, aOrder = groupSIPByGroup(sipSpec.Lines, groupOrder, moToLabel, symToLabel)
	}
	// Panel (a)'s groups are unrelated to the decay channels, so they take the generated
	// colours past the curated palette to avoid implying a shared meaning with (b)/(c),
	// unless a group asked for a custom colour via -sip-group. It keeps its own legend.
	//
	// A hole-resolved SIP (adcgo -holes) left ungrouped is split by vacancy site: the
	// sites are shades of that one hue, and the legend is drawn here (drawCornerLegend)
	// so its labels are typeset like the keys'.
	var aHoleColors map[string]color.Color
	if !p.panelSym && len(sipSpecs) == 0 {
		aHoleColors = sipHoleColors(sipSpec, aOrder)
	}
	aColors := sipColors
	var aNoSticks map[string]bool
	aLegend := aOrder
	if aHoleColors != nil {
		aColors = aHoleColors
		aNoSticks = map[string]bool{unresolvedChannel: true}
		aLegend = nil
		for _, ch := range aOrder {
			if !aNoSticks[ch] {
				aLegend = append(aLegend, ch)
			}
		}
	}
	pa, err := buildStickPanel(aLines, aOrder, abGrid,
		ees.SigmaFromFWHM(fwhmSIP), false, 1, p.overlay, p.stickHeight, p.absolute, len(activePalette), aHoleColors == nil, aColors, aNoSticks)
	if err != nil {
		return err
	}
	pa.X.Min, pa.X.Max = abLo, abHi
	pa.Y.Label.Text = "(a) SIP"
	pa.HideX() // no ticks/label here so (a) and (b) share one axis with no gap

	// Panel (b): DIP sticks with the decay-channel colouring. Its legend is drawn once
	// as a shared key in the gap above (c), so this panel adds none itself.
	//
	// With both spectra hole-resolved (adcgo -holes) no initial site is assumed: each
	// DIP stick is divided among the decay mechanisms by where the vacancies that feed
	// it sit (mechanismSticks), and panel (c) uses the same model (decaySigmas). What
	// cannot be assigned counts in the envelope but draws no sticks.
	cp := eesCurveParams{
		fwhm: p.fwhm, fwhmSIP: p.fwhmSIP, fwhmDIP: p.fwhmDIP, fwhmEES: p.fwhmEES,
		finChannels: p.finChannels, points: p.points, pad: p.pad,
		xRange: p.xRangeC, spinWeight: p.spinWeight,
	}
	holeMode := checkHoleSites(sipSpec, 1, p.sip) == nil && checkHoleSites(dipSpec, 2, p.dip) == nil
	bLines := dipSpec.Lines
	bOrder := channelOrder(*dipSpec)
	var bNoSticks map[string]bool
	switch {
	case holeMode:
		st, err := newEESSetup(sipSpec, dipSpec, cp)
		if err != nil {
			return err
		}
		sites, _, _ := holeSites(sipSpec, dipSpec)
		bLines, bOrder = mechanismSticks(dipSpec.Lines, sites, newVacancyFeed(sipSpec, sites, st))
		bNoSticks = map[string]bool{unresolvedChannel: true}
		cp.decay = splitMechanism
		if p.directional {
			cp.decay = splitDirectional
		}
	case p.dipFamily:
		bLines, bOrder = familyChannels(dipSpec.Lines)
		// Panel (c) and the shared key read their channels from this spectrum, so the
		// single relabelling keeps (b), (c) and the key consistent.
		dipSpec.Lines = bLines
	}
	// Channel→colour map shared by (b), (c) and the key: each decay family gets its
	// canonical hue (Meitner-Auger=orange, ICD=blue, ETMD=green) and a family's subchannels are
	// distinct shades of it, so a channel keeps the same colour across panels even when
	// (c) draws only a -fin-channels subset.
	//
	// A hole-resolved DIP (adcgo -holes) drawn against a SIP that is not hole-resolved
	// cannot be split by mechanism and keeps its final-state hole classes; they take the
	// hue of the mechanism they are the final states of (holeClassFamily).
	dipFam := channelFamily
	if f := holeClassFamily(dipSpec); f != nil && !p.dipFamily && !holeMode {
		dipFam = f
	}
	// bKey is panel (b)'s part of the key: its channels, less what draws no sticks.
	var bKey []string
	for _, ch := range bOrder {
		if !bNoSticks[ch] {
			bKey = append(bKey, ch)
		}
	}
	dipColors := channelColorsBy(bKey, dipFam)
	dipColors[unresolvedChannel] = unresolvedColor()
	pb, err := buildStickPanel(bLines, bOrder, abGrid,
		ees.SigmaFromFWHM(fwhmDIP), p.spinWeight, dipRatio, p.overlay, p.stickHeight, p.absolute, 0, false, dipColors, bNoSticks)
	if err != nil {
		return err
	}
	pb.X.Min, pb.X.Max = abLo, abHi
	pb.X.Label.Text = "E (eV)"
	pb.Y.Label.Text = "(b) DIP"

	// Panel (c): electron-emission spectrum on its own window (-xrange-c).
	//
	// With a reference system (-ref-sip/-ref-dip) this panel carries the MECHANISM
	// decomposition instead of the system's per-channel curves: the non-interacting
	// background is drawn as two stacked bands, Meitner-Auger under ICD, with the
	// system's own total over them. See panelRefFamilies for why that split is exact.
	decompose := p.refSIP != "" && p.refDIP != ""
	cAbsolute := p.absolute
	if decompose && !cAbsolute {
		// The system and its reference must share one absolute scale, or the background
		// is an arbitrary multiple of the curve drawn over it and the comparison is
		// meaningless. -mode ees-diff forces this for the same reason.
		cAbsolute = true
		fmt.Fprintf(os.Stderr, "plotspec: panel (c) forcing absolute intensities, "+
			"required to put the system and its reference on one scale\n")
	}
	cp.absolute = cAbsolute
	res, err := eesElectronCurve(sipSpec, dipSpec, cp)
	if err != nil {
		return err
	}
	pc := plot.New()
	pc.X.Min, pc.X.Max = res.eLo, res.eHi
	// Panel (c)'s abscissa is the EMITTED ELECTRON's kinetic energy eps, not the
	// state energy E that panels (a)/(b) share; labelling it "E" invited reading
	// the three panels on one axis.
	pc.X.Label.Text = "Emitted electron kinetic energy (eV)"
	pc.Y.Label.Text = "(c) Secondary EES"
	// Dash patterns for the shared key: the decomposition's own, or the ones given to
	// coincident per-channel curves below.
	var cDashes map[string][]vg.Length
	// Panel (c)'s curves share panel (b)'s colours while they are the same channels:
	// the mechanisms, each in its hue. Directional curves split every mechanism by
	// direction, one shade of its hue each.
	cLineColors := dipColors
	if p.directional {
		cLineColors = dipChannelColors(res.order)
		cLineColors[unresolvedChannel] = unresolvedColor()
	}
	if !decompose {
		cDashes = coincidentDashes(res.order, res.sigmas)
		for _, ch := range res.order {
			cline, err := plotter.NewLine(asXYs(res.eGrid, res.sigmas[ch]))
			if err != nil {
				return err
			}
			cline.Color = cLineColors[ch]
			cline.Width = vg.Points(1.5)
			cline.Dashes = cDashes[ch]
			pc.Add(cline)
		}
	}
	// Decomposition entries for the shared key, empty unless panel (c) decomposed.
	var cOrder []string
	var cColors map[string]color.Color
	if decompose {
		var err error
		if cOrder, cColors, cDashes, err = addPanelDecomposition(pc, res, p, bOrder); err != nil {
			return err
		}
	}

	// Compose the three panels onto one canvas.
	W := vg.Length(p.width) * vg.Inch
	H := vg.Length(p.height) * vg.Inch
	dc, save, err := newCanvas(p.out, W, H, p.dpi)
	if err != nil {
		return err
	}
	rect := dc.Rectangle
	height := rect.Max.Y - rect.Min.Y
	// Panel (c) stops sharing panel (b)'s channels once it decomposes, so its own
	// curves are appended to the same key rather than given a legend box of their own.
	keyOrder := bKey
	if len(cOrder) > 0 {
		keyOrder = append(append([]string{}, bKey...), cOrder...)
	} else if holeMode && !p.directional {
		// The shared key also names what only panel (c) draws: the unresolved share.
		keyOrder = append([]string{}, bKey...)
		for _, ch := range res.order {
			if _, ok := dipColors[ch]; !ok || bNoSticks[ch] {
				keyOrder = append(keyOrder, ch)
			}
		}
	}
	// Vertical gap between the (a)/(b) block and (c), which holds the shared key: 6%
	// of the figure, or as many key rows as the channels need plus one line of
	// padding, whichever is taller. A fixed gap clipped the key once both decay
	// directions doubled the channel count.
	// -directional gives (b) and (c) a key each, tagged with its panel, the (c) one in
	// a strip below panel (c); otherwise one untagged key is shared.
	keyWidth := rect.Max.X - rect.Min.X
	bKeyFam := func(ch string) string {
		if f := dipFam(ch); f != ch {
			return f
		}
		return keyFamily(ch)
	}
	var bTag, cTag string
	if p.directional {
		bTag, cTag = "(b)", "(c)"
	}
	gap := max(0.06*height, layoutKey(keyWidth, bTag, keyOrder, bKeyFam).keyHeight())
	var cKeyH vg.Length
	if p.directional {
		cKeyH = layoutKey(keyWidth, cTag, res.order, keyFamily).keyHeight()
	}
	cTop := rect.Min.Y + cKeyH + 0.34*height

	// Top region: panels (a) and (b), aligned and abutting (PadY 0).
	abCanvas := draw.Canvas{Canvas: dc.Canvas, Rectangle: vg.Rectangle{
		Min: vg.Point{X: rect.Min.X, Y: cTop + gap},
		Max: vg.Point{X: rect.Max.X, Y: rect.Max.Y},
	}}
	tiles := draw.Tiles{Rows: 2, Cols: 1, PadY: 0}
	canvases := plot.Align([][]*plot.Plot{{pa}, {pb}}, tiles, abCanvas)
	pa.Draw(canvases[0][0])
	pb.Draw(canvases[1][0])
	if aHoleColors != nil {
		drawCornerLegend(canvases[0][0], aLegend, func(ch string) color.Color { return aHoleColors[ch] })
	}

	// Shared (b)/(c) key in the gap between the two blocks: one entry per DIP
	// channel in the colour both panels use.
	keyCanvas := draw.Canvas{Canvas: dc.Canvas, Rectangle: vg.Rectangle{
		Min: vg.Point{X: rect.Min.X, Y: cTop},
		Max: vg.Point{X: rect.Max.X, Y: cTop + gap},
	}}
	if p.directional {
		drawChannelKey(keyCanvas, bTag, bKey, bKeyFam, func(ch string) color.Color { return dipColors[ch] }, nil)
		drawChannelKey(draw.Canvas{Canvas: dc.Canvas, Rectangle: vg.Rectangle{
			Min: vg.Point{X: rect.Min.X, Y: rect.Min.Y},
			Max: vg.Point{X: rect.Max.X, Y: rect.Min.Y + cKeyH},
		}}, cTag, res.order, keyFamily, func(ch string) color.Color { return cLineColors[ch] },
			func(ch string) []vg.Length { return cDashes[ch] })
	} else {
		drawChannelKey(keyCanvas, "", keyOrder, bKeyFam, func(ch string) color.Color {
			if c, ok := cColors[ch]; ok {
				return c
			}
			return dipColors[ch]
		}, func(ch string) []vg.Length { return cDashes[ch] })
	}

	// Bottom region: panel (c), narrower and horizontally inset, above its own key
	// when it has one.
	cCanvas := draw.Canvas{Canvas: dc.Canvas, Rectangle: vg.Rectangle{
		Min: vg.Point{X: rect.Min.X, Y: rect.Min.Y + cKeyH},
		Max: vg.Point{X: rect.Max.X, Y: cTop},
	}}
	pc.Draw(cCanvas)

	if err := save(); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "plotspec: wrote %s (3-panel figure; SIP fwhm %.2g, DIP fwhm %.2g)\n",
		p.out, fwhmSIP, fwhmDIP)
	return nil
}

// panelRefFamilies computes the non-interacting reference's electron spectrum on the
// same eps grid panel (c) uses, split into the two final-state families that identify
// the decay MECHANISM:
//
//	one-site (both holes on the SAME monomer) -> Meitner-Auger
//	two-site (one hole on EACH monomer)       -> ICD
//
// A monomer DIP calculation holds one-site states only -- it has no second site to put a
// hole on -- so the two-site family has to be built by self-convolving the monomer SIP,
// exactly as -ref-twosite does for -mode ees-diff.
//
// THE SPLIT IS EXACT, and that is why both families come out of ONE call. sigma carries
// the per-channel final-state envelope in its numerator but N(E), the cumulative TOTAL
// over every final state, in its denominator, and eesElectronCurve already honours that:
// it holds sFinTot fixed while restricting the numerator channel by channel. So the two
// curves returned here share one denominator and sum to the reference total. Computing
// the ICD curve from the two-site lines ALONE would rebuild N(E) out of that family only
// and overstate it badly -- the one mistake this decomposition invites.
func panelRefFamilies(refSIP, refDIP string, twoSiteWeight, twoSiteShift float64,
	cp eesCurveParams) (am, icd []float64, err error) {
	sipSpec, err := readSpectrum(refSIP)
	if err != nil {
		return nil, nil, fmt.Errorf("reference SIP: %w", err)
	}
	dipSpec, err := readSpectrum(refDIP)
	if err != nil {
		return nil, nil, fmt.Errorf("reference DIP: %w", err)
	}
	if len(sipSpec.Lines) == 0 {
		return nil, nil, fmt.Errorf("%s contains no lines", refSIP)
	}
	if len(dipSpec.Lines) == 0 {
		return nil, nil, fmt.Errorf("%s contains no lines", refDIP)
	}
	if twoSiteWeight <= 0 {
		return nil, nil, fmt.Errorf("-twosite-weight must be > 0 (got %g); the two-site family "+
			"IS the ICD channel, so panel (c) cannot decompose without it", twoSiteWeight)
	}
	nOne := len(dipSpec.Lines)
	dipSpec.Lines = append(dipSpec.Lines,
		twoSiteLines(sipSpec.Lines, twoSiteWeight, twoSiteShift)...)
	fmt.Fprintf(os.Stderr, "plotspec: panel (c) reference = %d one-site (Meitner-Auger) + "+
		"%d two-site (ICD) final states, weight %.3g, shift %.3g eV\n",
		nOne, len(dipSpec.Lines)-nOne, twoSiteWeight, twoSiteShift)

	// The reference's channel names are unrelated to the system's -- ghosting one monomer
	// breaks the C2 that relates the halves -- so -fin-channels must NOT be applied here.
	cp.finChannels = ""
	res, err := eesElectronCurve(sipSpec, dipSpec, cp)
	if err != nil {
		return nil, nil, fmt.Errorf("reference: %w", err)
	}
	am = make([]float64, len(res.eGrid))
	icd = make([]float64, len(res.eGrid))
	for _, ch := range res.order {
		dst := am
		if ch == twoSiteChannel {
			dst = icd
		}
		for i, v := range res.sigmas[ch] {
			dst[i] += v
		}
	}
	return am, icd, nil
}

// addPanelDecomposition draws panel (c)'s mechanism decomposition: the scaled
// non-interacting reference as two stacked bands -- Meitner-Auger, with ICD stacked on
// top of it -- and the system's own total plus the residual drawn over them. Stacked
// rather than overlaid because the two families are additive contributions to one
// background, so their sum is the quantity the system should be compared against.
func addPanelDecomposition(pc *plot.Plot, res eesResult, p panelParams, bOrder []string) (
	[]string, map[string]color.Color, map[string][]vg.Length, error) {
	scale := p.refScale
	if scale == 0 {
		scale = 2
	}
	if p.twoSiteShift == 0 {
		fmt.Fprintf(os.Stderr, "plotspec: -twosite-shift is 0, the strict R->inf limit, so the "+
			"ICD curve sits e^2/R too low (14.4/R(Angstrom) eV, R = monomer CENTROID separation)\n")
	}
	am, icd, err := panelRefFamilies(p.refSIP, p.refDIP, p.twoSiteWeight, p.twoSiteShift,
		eesCurveParams{
			fwhm: p.fwhm, fwhmSIP: p.fwhmSIP, fwhmDIP: p.fwhmDIP, fwhmEES: p.fwhmEES,
			points: p.points, pad: p.pad, xRange: p.xRangeC,
			absolute: true, spinWeight: p.spinWeight,
		})
	if err != nil {
		return nil, nil, nil, err
	}
	if len(am) != len(res.eGrid) {
		return nil, nil, nil, fmt.Errorf("reference grid has %d points, system grid %d; -xrange-c must pin both",
			len(am), len(res.eGrid))
	}
	sys := make([]float64, len(res.eGrid))
	for _, ch := range res.order {
		for i, v := range res.sigmas[ch] {
			sys[i] += v
		}
	}
	// THE ONE-SITE FAMILY IS NOT ALL AUGER. "Both holes on one monomer" covers two
	// distinct mechanisms relative to the initially ionized monomer A: both holes on A
	// is Meitner-Auger, both holes on B is ETMD(2):A->B. That is exactly what the factor 2 on the
	// monomer reference counts, so the one-site curve splits 1:1 between them -- exact,
	// not an approximation, because the homodimer's A and B are congruent. Verified
	// against the dimer's own classification (`adcgo -convert -dip -spectrum -mo` with
	// -group A/B): Meitner-Auger@A and ETMD(2):A->B come out at 420.149 each, equal to six digits.
	augerCurve := make([]float64, len(am))
	etmdCurve := make([]float64, len(am))
	icdCurve := make([]float64, len(am))
	refTot := make([]float64, len(am))
	diff := make([]float64, len(am))
	for i := range am {
		augerCurve[i] = scale * am[i] / 2
		etmdCurve[i] = augerCurve[i]
		icdCurve[i] = scale * icd[i]
		refTot[i] = augerCurve[i] + etmdCurve[i] + icdCurve[i]
		diff[i] = sys[i] - refTot[i]
	}

	// The labels deliberately START with "Meitner-Auger", "ETMD" and "ICD" so channelFamily
	// maps them onto the canonical decay hues (Meitner-Auger = orange, ICD = blue) that panels
	// (b)/(c) already use. The decomposition then reads exactly like a per-channel
	// panel (c), because it is drawn by the same rules: one plain 1.5pt line per curve,
	// coloured from dipChannelColors, with the key in the shared gap rather than a
	// legend box inside the panel.
	amLabel := "Meitner-Auger@A (1-site, on A)"
	etmdLabel := "ETMD(2):A->B (1-site, on B)"
	icdLabel := "ICD (2-site)"
	const sysLabel, diffLabel = "system", "system - reference"
	order := []string{amLabel, etmdLabel, icdLabel, sysLabel, diffLabel}
	// Colour the decomposition from the SAME namespace as panel (b)'s channels, or the
	// two compete for palette slots: an unrecognised family takes the next free slot, so
	// colouring these alone handed "system" the same purple panel (b) had already given
	// its own channel. Meitner-Auger/ICD keep their canonical hues either way (famBase pins them).
	// Meitner-Auger/ICD keep their canonical hues (famBase pins them to the first two palette
	// slots) alongside panel (b)'s own channels. The system and the residual are NOT
	// decay channels, so they are drawn in black rather than taking palette slots:
	// solid for the measured spectrum, dotted for what the reference cannot account for.
	all := dipChannelColors(append(append([]string{}, bOrder...), amLabel, etmdLabel, icdLabel))
	all[sysLabel] = color.RGBA{A: 255}
	all[diffLabel] = color.RGBA{A: 255}
	// Return ONLY the decomposition's own entries: panel (b) keeps drawing from its own
	// dipColors, and letting these shadow it would repaint (b)'s key swatches whenever a
	// shared family gained a member here.
	colors := make(map[string]color.Color, len(order))
	for _, ch := range order {
		colors[ch] = all[ch]
	}

	dotted := []vg.Length{vg.Points(2), vg.Points(2)}
	dashed := []vg.Length{vg.Points(6), vg.Points(3)}
	// Meitner-Auger and ETMD(2) COINCIDE exactly, so ETMD(2) is dashed: drawn solid it would sit
	// invisibly underneath Meitner-Auger and panel (c) would look as though it had no ETMD at all.
	for _, c := range []struct {
		name string
		y    []float64
		dash []vg.Length
	}{
		{amLabel, augerCurve, nil},
		{etmdLabel, etmdCurve, dashed},
		{icdLabel, icdCurve, nil},
		{sysLabel, sys, nil},
		{diffLabel, diff, dotted},
	} {
		line, err := plotter.NewLine(asXYs(res.eGrid, c.y))
		if err != nil {
			return nil, nil, nil, err
		}
		line.Color = colors[c.name]
		line.Width = vg.Points(1.5)
		line.Dashes = c.dash
		pc.Add(line)
	}

	if p.dataOut != "" {
		// %.17g for the same reason -mode ees-diff uses it: this file is written to be
		// re-analysed, and a float64 printed to fewer digits does not round-trip.
		var b strings.Builder
		fmt.Fprintf(&b, "# eps_eV\tsystem\tMeitnerAuger_1site_A\tETMD2_1site_B\tICD_2site\treference_total\tdifference\n")
		for i := range res.eGrid {
			fmt.Fprintf(&b, "%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\n",
				res.eGrid[i], sys[i], augerCurve[i], etmdCurve[i], icdCurve[i], refTot[i], diff[i])
		}
		if err := os.WriteFile(p.dataOut, []byte(b.String()), 0o644); err != nil {
			return nil, nil, nil, fmt.Errorf("write %s: %w", p.dataOut, err)
		}
		fmt.Fprintf(os.Stderr, "plotspec: panel (c) curves written to %s\n", p.dataOut)
	}
	return order, colors, map[string][]vg.Length{diffLabel: dotted, etmdLabel: dashed}, nil
}

// buildStickPanel constructs a stick-spectrum plot for lines grouped by the
// channel labels in order, each in its palette colour. Heights are normalised so
// the tallest stick is 1 (unless absolute), then scaled by stickHeight so the
// caller can keep the sticks below the overlay envelope. When overlay is set, a
// single thin Gaussian-broadened envelope of the *total* spectrum (summed over
// every channel/group, normalised to peak 1) is drawn over the sticks — one
// curve, not one per grouping. colorBase offsets the per-channel palette index,
// so a panel whose channels are unrelated to the decay-channel colouring (e.g.
// panel (a)'s symmetry groups) can skip past the curated palette slots into the
// generated colours. customColors overrides the palette colour for any channel
// present in it (e.g. -sip-group's #RRGGBB). legend controls whether this panel
// draws its own legend (panels (b)/(c) share one key instead). Channels in noSticks
// count in the envelope but draw no sticks and get no legend entry.
func buildStickPanel(lines []specLine, order []string, grid []float64, sigma float64,
	spinWeight bool, ratio float64, overlay bool, stickHeight float64, absolute bool, colorBase int, legend bool,
	customColors map[string]color.Color, noSticks map[string]bool) (*plot.Plot, error) {
	p := plot.New()
	p.Legend.Top = true

	colorIdx := map[string]int{}
	for i, ch := range order {
		colorIdx[ch] = i
	}
	colorOf := func(ch string) color.Color {
		if c, ok := customColors[ch]; ok {
			return c
		}
		return palette(colorBase + colorIdx[ch])
	}

	if stickHeight <= 0 {
		stickHeight = 1
	}
	var stickOrder []string
	for _, ch := range order {
		if !noSticks[ch] {
			stickOrder = append(stickOrder, ch)
		}
	}
	sticks := stickHeights(lines, stickOrder, spinWeight, ratio)
	norm := 1.0
	if !absolute {
		// Only the sticks inside the panel's window (the grid's span) set the
		// scale, so a taller line outside it cannot squash the visible ones.
		if m := maxXYIn(sticks, grid[0], grid[len(grid)-1]); m > 0 {
			norm = m
		}
	}
	stem := newStemPlot(vg.Points(2), grid[0], grid[len(grid)-1])
	for _, ch := range stickOrder {
		col := colorOf(ch)
		for _, pt := range sticks[ch] {
			stem.sticks = append(stem.sticks, stem3{x: pt.X, y: pt.Y / norm * stickHeight, color: col})
		}
		if legend && len(sticks[ch]) > 0 {
			p.Legend.Add(ch, stemThumb{color: col, width: vg.Points(2)})
		}
	}
	p.Add(stem)

	if overlay {
		curves := broaden(lines, order, grid, sigma, spinWeight, ratio)
		// Total envelope: sum every channel/group so the overlay shows the whole
		// spectrum as one curve rather than one per grouping.
		total := make([]float64, len(grid))
		for _, ch := range order {
			for i, y := range curves[ch] {
				total[i] += y
			}
		}
		if !absolute {
			if m := maxSlice(total); m > 0 {
				for i := range total {
					total[i] /= m
				}
			}
		}
		line, err := plotter.NewLine(asXYs(grid, total))
		if err != nil {
			return nil, err
		}
		line.Color = overlayColor
		line.Width = vg.Points(1.5)
		p.Add(line)
	}
	return p, nil
}

// drawChannelKey draws a channel key centred in canvas c: one colour swatch plus
// channel label per entry, laid out by layoutKey. tag, when set, is drawn left of the
// first row and says which panel the key belongs to ("(b)"); the key shared by panels
// (b) and (c) has none. colorFor maps each channel to its hue, dashFor (optional) to
// the dash pattern of its curve.
func drawChannelKey(c draw.Canvas, tag string, order []string, family func(string) string,
	colorFor func(string) color.Color, dashFor func(string) []vg.Length) {
	if len(order) == 0 {
		return
	}
	sty := keyTextStyle()
	lay := layoutKey(c.Max.X-c.Min.X, tag, order, family)
	tagW := keyTagWidth(tag)

	// Rows stacked and vertically centred in the key canvas.
	top := (c.Min.Y+c.Max.Y)/2 + lay.lh*vg.Length(len(lay.rows)-1)/2
	left := c.Min.X + (c.Max.X-c.Min.X-lay.width)/2
	if tag != "" {
		c.FillText(sty, vg.Point{X: left, Y: top}, tag)
	}
	for r, rw := range lay.rows {
		y := top - lay.lh*vg.Length(r)
		x := left + tagW
		for k, ch := range rw {
			ls := draw.LineStyle{Color: colorFor(ch), Width: vg.Points(2)}
			if dashFor != nil {
				ls.Dashes = dashFor(ch)
			}
			c.StrokeLine2(ls, x, y, x+keyThumb, y)
			drawLabel(c, sty, vg.Point{X: x + keyThumb + keyTGap, Y: y}, ch)
			if lay.colW != nil {
				x += lay.colW[k] + keyEGap
			} else {
				x += keyEntryWidth(sty, ch) + keyEGap
			}
		}
	}
}

// Key geometry: swatch width, swatch→label spacing, entry→entry spacing.
const (
	keyThumb vg.Length = 18
	keyTGap  vg.Length = 4
	keyEGap  vg.Length = 16
)

// keyTextStyle is the label style of the channel keys.
func keyTextStyle() text.Style {
	sty := plot.NewLegend().TextStyle
	sty.YAlign = text.YCenter
	return sty
}

// keyEntryWidth is the width of one key entry: swatch, gap and label.
func keyEntryWidth(sty text.Style, ch string) vg.Length {
	return keyThumb + keyTGap + labelWidth(sty, ch)
}

// keyTagWidth is the room a key's panel tag takes left of its entries, 0 without one.
func keyTagWidth(tag string) vg.Length {
	if tag == "" {
		return 0
	}
	return keyTextStyle().Width(tag) + keyEGap
}

// keyLayout is a key's arrangement: its rows of entries, the column widths when the
// rows are an aligned grid (nil for a single row of natural widths), the line height
// and the overall width, tag included.
type keyLayout struct {
	rows  [][]string
	colW  []vg.Length
	lh    vg.Length
	width vg.Length
}

// layoutKey arranges the key entries within width, so the caller can size the key's
// canvas before drawing it (drawChannelKey uses the same layout).
//
// Entries that fit side by side make one row. Otherwise they become a grid of
// aligned columns in which a family of several starts a new row and ends it: one row
// per decay mechanism, its subchannels side by side, so the key of a two-site system
// reads as a table with a column per initial site. Families of one simply fill rows.
// The grid takes as many columns as fit, a family with more members wrapping onto
// further rows. An entry alone in its row spans the columns and does not widen them.
func layoutKey(width vg.Length, tag string, order []string, family func(string) string) keyLayout {
	sty := keyTextStyle()
	lay := keyLayout{lh: sty.Height("Ag") + vg.Points(2)} // line height with a little leading
	tagW := keyTagWidth(tag)
	avail := width - 2*keyEGap - tagW

	var natural vg.Length
	for i, ch := range order {
		natural += keyEntryWidth(sty, ch)
		if i != 0 {
			natural += keyEGap
		}
	}
	if natural <= avail || len(order) <= 1 {
		lay.rows = [][]string{order}
		lay.width = tagW + natural
		return lay
	}

	members := map[string]int{}
	for _, ch := range order {
		members[family(ch)]++
	}
	// A row breaks between two families when either has several members.
	breaks := func(prev, ch string) bool {
		fp, fc := family(prev), family(ch)
		return fp != fc && (members[fp] > 1 || members[fc] > 1)
	}
	for ncol := len(order); ncol >= 1; ncol-- {
		var rows [][]string
		var row []string
		for i, ch := range order {
			if len(row) > 0 && (len(row) == ncol || breaks(order[i-1], ch)) {
				rows = append(rows, row)
				row = nil
			}
			row = append(row, ch)
		}
		rows = append(rows, row)

		var colW []vg.Length
		var lone vg.Length
		for _, rw := range rows {
			if len(rw) == 1 {
				lone = max(lone, keyEntryWidth(sty, rw[0]))
				continue
			}
			for k, ch := range rw {
				if k == len(colW) {
					colW = append(colW, 0)
				}
				colW[k] = max(colW[k], keyEntryWidth(sty, ch))
			}
		}
		if colW == nil { // every row holds one entry: a single column
			colW = []vg.Length{lone}
		}
		grid := vg.Length(len(colW)-1) * keyEGap
		for _, w := range colW {
			grid += w
		}
		if w := max(grid, lone); w <= avail || ncol == 1 {
			lay.rows, lay.colW, lay.width = rows, colW, tagW+w
			return lay
		}
	}
	return lay
}

// keyHeight is the canvas height a key needs: its rows plus one line of padding.
func (l keyLayout) keyHeight() vg.Length {
	return l.lh * vg.Length(len(l.rows)+1)
}

// labelRun is a stretch of a channel label: text on the baseline, a superscript
// (raised, smaller; its text is the exponent's digits and neg says it has a minus
// sign), or an arrow.
type labelRun struct {
	text  string
	sup   bool
	neg   bool
	arrow bool
}

// labelRuns splits a channel label into the runs it is typeset as. The labels are
// plain ASCII in the spectrum files; in a figure "A->B" is drawn with an arrow and a
// hole count "A^-1" as a true superscript.
//
// Neither the arrow nor the superscript minus is drawn as a character. The plot font
// has no superscript-minus glyph, and the PDF backend writes text in a one-byte
// encoding that has neither U+2212 nor U+2192: both came out as mojibake in a PDF
// while a PNG of the same figure looked right. drawLabel strokes them as lines, which
// every backend renders alike.
func labelRuns(label string) []labelRun {
	var runs []labelRun
	text := func(t string) {
		if t != "" {
			runs = append(runs, labelRun{text: t})
		}
	}
	for label != "" {
		i := strings.IndexAny(label, "^-")
		if i < 0 {
			text(label)
			break
		}
		switch {
		case strings.HasPrefix(label[i:], "->"):
			text(label[:i])
			runs = append(runs, labelRun{arrow: true})
			label = label[i+2:]
		case label[i] == '^':
			j := i + 1
			neg := j < len(label) && label[j] == '-'
			if neg {
				j++
			}
			k := j
			for k < len(label) && label[k] >= '0' && label[k] <= '9' {
				k++
			}
			if k == j { // a caret that starts no exponent stays as it is
				text(label[:i+1])
				label = label[i+1:]
				continue
			}
			text(label[:i])
			runs = append(runs, labelRun{text: label[j:k], sup: true, neg: neg})
			label = label[k:]
		default: // a plain hyphen
			text(label[:i+1])
			label = label[i+1:]
		}
	}
	// Adjacent plain runs (split at a hyphen or a bare caret) are one run again.
	var out []labelRun
	for _, r := range runs {
		if n := len(out); n > 0 && !r.sup && !r.arrow && !out[n-1].sup && !out[n-1].arrow {
			out[n-1].text += r.text
			continue
		}
		out = append(out, r)
	}
	return out
}

// supStyle is the style of a superscript run next to text in sty.
func supStyle(sty text.Style) text.Style {
	sty.Font.Size *= 0.7
	return sty
}

// Geometry of the stroked parts of a label, in units of the font size: the
// superscript minus (length, gap to the digits) and the arrow (length, padding
// either side, head size).
const (
	supMinusLen = 0.30
	supMinusGap = 0.04
	arrowLen    = 0.75
	arrowPad    = 0.12
	arrowHead   = 0.16
)

// runWidth is the drawn width of one label run in sty.
func runWidth(sty text.Style, r labelRun) vg.Length {
	switch {
	case r.arrow:
		return sty.Font.Size * (arrowLen + 2*arrowPad)
	case r.sup:
		w := supStyle(sty).Width(r.text)
		if r.neg {
			w += sty.Font.Size * (supMinusLen + supMinusGap)
		}
		return w
	}
	return sty.Width(r.text)
}

// labelWidth is the drawn width of a channel label (see labelRuns).
func labelWidth(sty text.Style, label string) vg.Length {
	var w vg.Length
	for _, r := range labelRuns(label) {
		w += runWidth(sty, r)
	}
	return w
}

// drawLabel draws a channel label with its left edge at pt (see labelRuns). sty is
// vertically centred on pt; superscripts are raised by a third of the font size.
func drawLabel(c draw.Canvas, sty text.Style, pt vg.Point, label string) {
	size := sty.Font.Size
	stroke := draw.LineStyle{Color: sty.Color, Width: size / 20}
	x := pt.X
	for _, r := range labelRuns(label) {
		switch {
		case r.arrow:
			// On the math axis, a little below the centre of the text box.
			y := pt.Y - 0.08*size
			x0, x1 := x+arrowPad*size, x+(arrowPad+arrowLen)*size
			h := arrowHead * size
			c.StrokeLine2(stroke, x0, y, x1, y)
			c.StrokeLines(stroke, []vg.Point{{X: x1 - h, Y: y + h*0.7}, {X: x1, Y: y}, {X: x1 - h, Y: y - h*0.7}})
		case r.sup:
			y := pt.Y + size/3
			xd := x
			if r.neg {
				c.StrokeLine2(stroke, x, y, x+supMinusLen*size, y)
				xd += (supMinusLen + supMinusGap) * size
			}
			c.FillText(supStyle(sty), vg.Point{X: xd, Y: y}, r.text)
		default:
			c.FillText(sty, vg.Point{X: x, Y: pt.Y}, r.text)
		}
		x += runWidth(sty, r)
	}
}

// drawCornerLegend draws a legend in the top-right corner of a panel's canvas, label
// then swatch as the built-in legend does, but with typeset labels (drawLabel).
func drawCornerLegend(c draw.Canvas, order []string, colorFor func(string) color.Color) {
	sty := keyTextStyle()
	lh := sty.Height("Ag") + vg.Points(2)
	for i, ch := range order {
		y := c.Max.Y - lh*(vg.Length(i)+0.5)
		c.StrokeLine2(draw.LineStyle{Color: colorFor(ch), Width: vg.Points(2)}, c.Max.X-keyThumb, y, c.Max.X, y)
		drawLabel(c, sty, vg.Point{X: c.Max.X - keyThumb - keyTGap - labelWidth(sty, ch), Y: y}, ch)
	}
}

// keyFamily groups key entries into rows: a decay channel by its mechanism, anything
// else together.
func keyFamily(ch string) string {
	switch f := channelFamily(ch); f {
	case "Meitner-Auger", "ICD", "ETMD":
		return f
	}
	return ""
}

// holeClassFamily maps the final-state hole classes of a hole-resolved DIP spectrum
// (adcgo -holes; every line carries its two hole sites) to the decay family whose hue
// they take: one-site classes A^-2 are the Meitner-Auger final states (orange), two-site
// classes A^-1 B^-1 the ICD final states (blue). The classes carry no direction, so the
// ETMD hue appears only where an initial site is known, in panel (c) of -directional.
// Returns nil when the spectrum is not hole-resolved.
func holeClassFamily(spec *spectrum) func(string) string {
	fam := map[string]string{}
	for _, l := range spec.Lines {
		if len(l.Sites) != 2 {
			return nil
		}
		if l.Sites[0] == l.Sites[1] {
			fam[l.Channel] = "Meitner-Auger"
		} else {
			fam[l.Channel] = "ICD"
		}
	}
	return func(ch string) string {
		if f, ok := fam[ch]; ok {
			return f
		}
		return channelFamily(ch)
	}
}

// sipHoleColors colours the site channels of a hole-resolved SIP spectrum (adcgo
// -holes): shades of the one hue panel (a) uses for an ungrouped spectrum, darkest
// first like the directions of a decay family. The unresolved share gets no colour:
// panel (a) counts it in the envelope but draws and labels the located sites only.
// Returns nil when no line carries a hole site.
func sipHoleColors(spec *spectrum, order []string) map[string]color.Color {
	resolved := false
	for _, l := range spec.Lines {
		if len(l.Sites) == 1 {
			resolved = true
		} else if l.Channel != unresolvedChannel {
			return nil
		}
	}
	if !resolved {
		return nil
	}
	var sites []string
	for _, ch := range order {
		if ch != unresolvedChannel {
			sites = append(sites, ch)
		}
	}
	out := map[string]color.Color{}
	for k, ch := range sites {
		out[ch] = shadeColor(palette(len(activePalette)), k, len(sites))
	}
	return out
}

// coincidentDashes gives a dash pattern to every curve that coincides with one drawn
// before it, so both stay visible. Channels can be equal by symmetry: the two
// directions of a homodimer whose halves are equivalent, or its Meitner-Auger and
// ETMD(2) one-site weights. Drawn solid, the later curve hides the earlier one
// exactly and panel (c) appears to be missing a channel. Curves match when
// they differ nowhere by more than 1e-9 of the larger curve's peak; the k-th repeat of
// a curve takes the k-th pattern, cycling if there are more repeats than patterns.
func coincidentDashes(order []string, curves map[string][]float64) map[string][]vg.Length {
	patterns := [][]vg.Length{
		{vg.Points(6), vg.Points(3)},
		{vg.Points(2), vg.Points(2)},
		{vg.Points(6), vg.Points(2), vg.Points(2), vg.Points(2)},
	}
	same := func(a, b []float64) bool {
		if len(a) != len(b) {
			return false
		}
		peak := 0.0
		for i := range a {
			peak = max(peak, math.Abs(a[i]), math.Abs(b[i]))
		}
		for i := range a {
			if math.Abs(a[i]-b[i]) > 1e-9*peak {
				return false
			}
		}
		return true
	}
	dashes := map[string][]vg.Length{}
	for i, ch := range order {
		repeats := 0
		for _, prev := range order[:i] {
			if same(curves[ch], curves[prev]) {
				repeats++
			}
		}
		if repeats > 0 {
			dashes[ch] = patterns[(repeats-1)%len(patterns)]
		}
	}
	return dashes
}

// sipGroupFlag is the -sip-group flag. It is bool-like (IsBoolFlag), so a bare
// "-sip-group" (Set called with "true") requests the interactive grouping
// dialogue, while "-sip-group=SPEC" appends a group spec. Repeatable.
type sipGroupFlag struct {
	specs       *multiFlag
	interactive *bool
}

func (f sipGroupFlag) String() string   { return "" }
func (f sipGroupFlag) IsBoolFlag() bool { return true }
func (f sipGroupFlag) Set(v string) error {
	if v == "true" { // bare -sip-group
		*f.interactive = true
		return nil
	}
	return f.specs.Set(v)
}

// moInfo is one SIP molecular orbital: its MO index and symmetry.
type moInfo struct{ mo, sym int }

// sipMOSym extracts a SIP line's MO index and symmetry from its "MO N (sym S)"
// channel label. The symmetry is the SCF MO-table value carried in that label —
// the same value the stick-spectrum legend ("the plotting key") displays — so
// grouping stays consistent with it. Note this MO-table sym can differ from the
// ADC `irrep` block number for the same line; the label's value is the one used
// for display and grouping. ok is false when the line is not a "MO N (sym S)"
// SIP channel.
func sipMOSym(l specLine) (mo, sym int, ok bool) {
	if _, err := fmt.Sscanf(l.Channel, "MO %d (sym %d)", &mo, &sym); err != nil {
		return 0, 0, false
	}
	return mo, sym, true
}

// distinctSIPMOs returns the distinct MOs found in the SIP lines, sorted by MO
// number, each tagged with its authoritative symmetry (see sipMOSym). Lines that
// are not "MO N (sym S)" SIP channels are ignored.
func distinctSIPMOs(lines []specLine) []moInfo {
	seen := map[int]moInfo{}
	for _, l := range lines {
		if mo, sym, ok := sipMOSym(l); ok {
			seen[mo] = moInfo{mo: mo, sym: sym}
		}
	}
	out := make([]moInfo, 0, len(seen))
	for _, mi := range seen {
		out = append(out, mi)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].mo < out[j].mo })
	return out
}

// parseSIPGroups parses -sip-group specs ("label=tok[,tok]") into the ordered
// list of group labels, an MO→label lookup and a sym→label lookup. Each token is
// either a bare MO number ("12") or a whole symmetry ("sym3"). An MO or a
// symmetry may appear in only one group. A label may carry an optional "#RRGGBB"
// (or "#RGB") suffix requesting a custom colour for that group; those are
// returned in customColors keyed by the (colour-stripped) label. A group without
// a suffix keeps its auto-generated colour.
func parseSIPGroups(specs []string) (order []string, moToLabel, symToLabel map[int]string, customColors map[string]color.Color, err error) {
	moToLabel = map[int]string{}
	symToLabel = map[int]string{}
	customColors = map[string]color.Color{}
	for _, spec := range specs {
		eq := strings.IndexByte(spec, '=')
		if eq <= 0 {
			return nil, nil, nil, nil, fmt.Errorf("invalid -sip-group %q: want LABEL[#RRGGBB]=MO[,MO,symN...]", spec)
		}
		label := strings.TrimSpace(spec[:eq])
		// Optional "#RRGGBB" custom-colour suffix on the label.
		if h := strings.IndexByte(label, '#'); h >= 0 {
			col, cerr := parseHexColor(label[h+1:])
			if cerr != nil {
				return nil, nil, nil, nil, fmt.Errorf("invalid -sip-group %q: %w", spec, cerr)
			}
			label = strings.TrimSpace(label[:h])
			customColors[label] = col
		}
		if label == "" {
			return nil, nil, nil, nil, fmt.Errorf("invalid -sip-group %q: empty label", spec)
		}
		order = append(order, label)
		for _, tok := range strings.Split(spec[eq+1:], ",") {
			tok = strings.TrimSpace(tok)
			if tok == "" {
				continue
			}
			if rest, isSym := strings.CutPrefix(tok, "sym"); isSym {
				s, cerr := strconv.Atoi(strings.TrimSpace(rest))
				if cerr != nil {
					return nil, nil, nil, nil, fmt.Errorf("invalid -sip-group %q: bad symmetry %q", spec, tok)
				}
				if prev, ok := symToLabel[s]; ok {
					return nil, nil, nil, nil, fmt.Errorf("-sip-group: symmetry %d assigned to both %q and %q", s, prev, label)
				}
				symToLabel[s] = label
				continue
			}
			m, cerr := strconv.Atoi(tok)
			if cerr != nil {
				return nil, nil, nil, nil, fmt.Errorf("invalid -sip-group %q: bad MO %q (want a number or symN)", spec, tok)
			}
			if prev, ok := moToLabel[m]; ok {
				return nil, nil, nil, nil, fmt.Errorf("-sip-group: MO %d assigned to both %q and %q", m, prev, label)
			}
			moToLabel[m] = label
		}
	}
	return order, moToLabel, symToLabel, customColors, nil
}

// promptSIPGrouping interactively collects panel (a) MO groupings from the user,
// mirroring ADCanalysis's decay-site prompt. It lists every MO (with its
// symmetry) and reads "NAME = MO, MO, symN ..." lines until an empty line. It
// returns the accepted definitions as -sip-group spec strings (so the caller
// parses them through the same path as the flag). Ungrouped MOs are left for
// groupSIPByGroup to fold into their default "sym S" group.
func promptSIPGrouping(w io.Writer, in *bufio.Scanner, mos []moInfo) []string {
	if len(mos) == 0 {
		return nil
	}
	syms := map[int]bool{}
	valid := map[int]bool{}
	var list []string
	for _, mi := range mos {
		valid[mi.mo] = true
		syms[mi.sym] = true
		list = append(list, fmt.Sprintf("MO %d (sym %d)", mi.mo, mi.sym))
	}
	fmt.Fprintf(w, "\nAvailable MOs (panel a): %s\n", strings.Join(list, ", "))
	fmt.Fprintln(w, "Group them as  NAME = MO, MO, ...  (or symN for a whole symmetry)")
	fmt.Fprintln(w, "Append #RRGGBB to NAME for a custom colour, e.g.  core#e41a1c = 1, 2")
	fmt.Fprintln(w, "Press Enter on an empty line to finish; ungrouped MOs stay in their symmetry group.")

	used := map[int]bool{}     // MOs already assigned
	usedSym := map[int]bool{}  // whole symmetries already assigned
	names := map[string]bool{} // labels already used (colour-stripped)
	var specs []string
	for {
		fmt.Fprint(w, "group> ")
		if !in.Scan() {
			break
		}
		line := strings.TrimSpace(in.Text())
		if line == "" {
			break
		}
		rawName, mem, ok := strings.Cut(line, "=")
		rawName = strings.TrimSpace(rawName)
		name := rawName
		if h := strings.IndexByte(name, '#'); h >= 0 {
			name = strings.TrimSpace(name[:h])
		}
		if !ok || name == "" {
			fmt.Fprintln(w, "  format: NAME = MO, MO, ...")
			continue
		}
		if names[name] {
			fmt.Fprintf(w, "  group %q already defined\n", name)
			continue
		}
		var toks []string
		bad := false
		for _, t := range strings.Split(mem, ",") {
			t = strings.TrimSpace(t)
			if t == "" {
				continue
			}
			if rest, isSym := strings.CutPrefix(t, "sym"); isSym {
				s, err := strconv.Atoi(strings.TrimSpace(rest))
				switch {
				case err != nil || !syms[s]:
					fmt.Fprintf(w, "  unknown symmetry %q\n", t)
					bad = true
				case usedSym[s]:
					fmt.Fprintf(w, "  symmetry %d already grouped\n", s)
					bad = true
				default:
					usedSym[s] = true
					toks = append(toks, fmt.Sprintf("sym%d", s))
				}
			} else {
				m, err := strconv.Atoi(t)
				switch {
				case err != nil || !valid[m]:
					fmt.Fprintf(w, "  unknown MO %q\n", t)
					bad = true
				case used[m]:
					fmt.Fprintf(w, "  MO %d already grouped\n", m)
					bad = true
				default:
					used[m] = true
					toks = append(toks, strconv.Itoa(m))
				}
			}
			if bad {
				break
			}
		}
		if bad || len(toks) == 0 {
			continue
		}
		names[name] = true
		specs = append(specs, rawName+"="+strings.Join(toks, ","))
		fmt.Fprintf(w, "  group %q = %s\n", name, strings.Join(toks, ", "))
	}
	return specs
}

// parseHexColor parses a hex colour — "RRGGBB" or shorthand "RGB", with an
// optional leading '#' — into an opaque RGBA.
func parseHexColor(s string) (color.RGBA, error) {
	s = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(s), "#"))
	v, err := strconv.ParseUint(s, 16, 32)
	if err != nil {
		return color.RGBA{}, fmt.Errorf("bad hex colour %q", s)
	}
	switch len(s) {
	case 3: // RGB shorthand: each nibble is doubled (f -> ff).
		return color.RGBA{
			R: uint8((v>>8)&0xf) * 0x11,
			G: uint8((v>>4)&0xf) * 0x11,
			B: uint8(v&0xf) * 0x11,
			A: 0xff,
		}, nil
	case 6:
		return color.RGBA{
			R: uint8(v >> 16),
			G: uint8(v >> 8),
			B: uint8(v),
			A: 0xff,
		}, nil
	default:
		return color.RGBA{}, fmt.Errorf("bad hex colour %q: want RGB or RRGGBB", s)
	}
}

// groupSIPByGroup rewrites each SIP line's channel ("MO N (sym S)") to its group
// label: an explicit MO group (moToLabel[N]) wins, else an explicit symmetry
// group (symToLabel[S]), else the MO falls into a default "sym S" group. The
// returned order lists the explicit groups first (in spec order), then the
// default "sym S" groups that actually received a line, by ascending symmetry.
func groupSIPByGroup(lines []specLine, groupOrder []string, moToLabel, symToLabel map[int]string) ([]specLine, []string) {
	out := make([]specLine, len(lines))
	seen := map[string]bool{}
	var order []string
	for _, l := range groupOrder {
		if !seen[l] {
			seen[l] = true
			order = append(order, l)
		}
	}
	var defaultSyms []int
	defaultSeen := map[int]bool{}
	for i, l := range lines {
		label := l.Channel
		if mo, sym, ok := sipMOSym(l); ok {
			switch {
			case moToLabel[mo] != "":
				label = moToLabel[mo]
			case symToLabel[sym] != "":
				label = symToLabel[sym]
			default:
				label = fmt.Sprintf("sym %d", sym)
				if !defaultSeen[sym] {
					defaultSeen[sym] = true
					defaultSyms = append(defaultSyms, sym)
				}
			}
		}
		out[i] = l
		out[i].Channel = label
	}
	sort.Ints(defaultSyms)
	for _, s := range defaultSyms {
		label := fmt.Sprintf("sym %d", s)
		if !seen[label] {
			seen[label] = true
			order = append(order, label)
		}
	}
	// Fall back to the spectrum's own channels for anything that resolved to neither a requested
	// group nor an "MO N (sym S)" label.
	//
	// WITHOUT THIS, A BARE SPECTRUM DRAWS AN EMPTY PANEL AND SAYS NOTHING. sipMOSym only matches the
	// per-orbital channel names that `adcgo -sip -spectrum` emits; `-sip -bare` emits a single
	// "states" channel, and -convert has no grouped SIP path at all, so a bare document is what a
	// panel figure usually has to hand. Every label then missed both maps, order came back empty, and
	// panel (a) rendered as a flat line on a -1..1 axis — a plausible-looking figure with the data
	// silently absent, which is the worst way for this to fail.
	for _, l := range out {
		if !seen[l.Channel] {
			seen[l.Channel] = true
			order = append(order, l.Channel)
		}
	}
	return out, order
}

// isInteractive reports whether f is a terminal, so the -sip-group dialogue only
// prompts when there is a user to answer it.
func isInteractive(f *os.File) bool {
	fi, err := f.Stat()
	if err != nil {
		return false
	}
	return fi.Mode()&os.ModeCharDevice != 0
}

// newCanvas creates a drawing canvas for out (by extension) and returns it with a
// save closure that writes the rendered canvas to out. PNG/JPEG honour dpi;
// SVG/PDF are vector. It is the multi-plot analogue of savePlot.
func newCanvas(out string, w, h vg.Length, dpi int) (draw.Canvas, func() error, error) {
	ext := strings.ToLower(out)
	switch {
	case strings.HasSuffix(ext, ".png") || strings.HasSuffix(ext, ".jpg") || strings.HasSuffix(ext, ".jpeg"):
		c := vgimg.NewWith(vgimg.UseDPI(dpi), vgimg.UseWH(w, h))
		save := func() error {
			f, err := os.Create(out)
			if err != nil {
				return fmt.Errorf("create %s: %w", out, err)
			}
			defer f.Close()
			if err := png.Encode(f, c.Image()); err != nil {
				return fmt.Errorf("write %s: %w", out, err)
			}
			return nil
		}
		return draw.New(c), save, nil
	case strings.HasSuffix(ext, ".svg"):
		c := vgsvg.New(w, h)
		save := func() error {
			f, err := os.Create(out)
			if err != nil {
				return fmt.Errorf("create %s: %w", out, err)
			}
			defer f.Close()
			if _, err := c.WriteTo(f); err != nil {
				return fmt.Errorf("write %s: %w", out, err)
			}
			return nil
		}
		return draw.New(c), save, nil
	case strings.HasSuffix(ext, ".pdf"):
		c := vgpdf.New(w, h)
		save := func() error {
			f, err := os.Create(out)
			if err != nil {
				return fmt.Errorf("create %s: %w", out, err)
			}
			defer f.Close()
			if _, err := c.WriteTo(f); err != nil {
				return fmt.Errorf("write %s: %w", out, err)
			}
			return nil
		}
		return draw.New(c), save, nil
	default:
		return draw.Canvas{}, nil, fmt.Errorf("unsupported output extension for %s (use .png/.svg/.pdf)", out)
	}
}

// eesCurveParams bundles the inputs to eesElectronCurve.
type eesCurveParams struct {
	fwhm, fwhmSIP, fwhmDIP, fwhmEES float64
	finChannels                     string
	points                          int
	pad                             float64
	xRange                          string
	absolute, spinWeight            bool
	// decay selects what the curves are when both spectra are hole-resolved (adcgo
	// -holes): splitDirectional gives one per decay channel and direction,
	// splitMechanism one per mechanism summed over directions (decaySigmas). The
	// default, splitChannels, is one curve per DIP channel as the spectrum labels them.
	decay decayMode
}

// decayMode is how the electron spectrum of hole-resolved spectra is split.
type decayMode int

const (
	splitChannels decayMode = iota
	splitMechanism
	splitDirectional
)

// eesResult is the output of eesElectronCurve: the electron kinetic-energy grid,
// one (optionally normalised) partial-intensity curve per decay channel (sigmas,
// keyed by channel; order gives the canonical drawing order), the axis bounds,
// and the resolved SIP/DIP FWHMs (after defaulting to -fwhm).
type eesResult struct {
	eGrid            []float64
	sigmas           map[string][]float64
	order            []string
	eLo, eHi         float64
	fwhmSIP, fwhmDIP float64
}

// eesSetup is what every use of the electron-spectrum model shares: the energy grid,
// the lines and envelope options of both spectra, the total DIP envelope whose
// running integral is N(E), and the double-ionization onset.
type eesSetup struct {
	grid               []float64
	sipLines, dipLines []ees.Line
	sipOpt, dipOpt     ees.EnvelopeOptions
	sFinTot            []float64
	dipThreshold       float64
	fwhmSIP, fwhmDIP   float64
}

// newEESSetup resolves the widths and builds the grid and envelopes of the model.
func newEESSetup(sipSpec, dipSpec *spectrum, p eesCurveParams) (eesSetup, error) {
	var st eesSetup
	if len(sipSpec.Lines) == 0 || len(dipSpec.Lines) == 0 {
		return st, fmt.Errorf("electron-emission spectrum needs non-empty SIP and DIP spectra")
	}
	fwhmSIP, fwhmDIP := p.fwhmSIP, p.fwhmDIP
	if fwhmSIP <= 0 {
		fwhmSIP = p.fwhm
	}
	if fwhmDIP <= 0 {
		fwhmDIP = p.fwhm
	}
	// -fwhm-ees, when set, overrides both envelope widths used inside the
	// electron-spectrum convolution. This decouples the EES broadening from the
	// panel (a)/(b) total-envelope overlays, which keep -fwhm-sip/-fwhm-dip.
	if p.fwhmEES > 0 {
		fwhmSIP, fwhmDIP = p.fwhmEES, p.fwhmEES
	}
	if fwhmSIP <= 0 || fwhmDIP <= 0 {
		return st, fmt.Errorf("fwhm must be > 0")
	}

	sipLines := toEESLines(sipSpec.Lines)
	dipLines := toEESLines(dipSpec.Lines)

	// Shared energy grid spanning both spectra ±pad; starting below the lowest
	// DIP state so the cumulative N(E) effectively integrates from threshold.
	lo, hi := sipLines[0].Energy, sipLines[0].Energy
	for _, l := range append(append([]ees.Line{}, sipLines...), dipLines...) {
		lo = math.Min(lo, l.Energy)
		hi = math.Max(hi, l.Energy)
	}
	lo -= p.pad
	hi += p.pad
	grid := linspace(lo, hi, p.points)

	ratio := dipSpec.Meta.SingletTripletRatio
	if ratio == 0 {
		ratio = 1
	}

	st.grid, st.sipLines, st.dipLines = grid, sipLines, dipLines
	st.fwhmSIP, st.fwhmDIP = fwhmSIP, fwhmDIP
	st.sipOpt = ees.EnvelopeOptions{Sigma: ees.SigmaFromFWHM(fwhmSIP)}
	st.dipOpt = ees.EnvelopeOptions{Sigma: ees.SigmaFromFWHM(fwhmDIP), SpinWeight: p.spinWeight, Ratio: ratio}
	st.sFinTot = ees.Envelope(dipLines, grid, st.dipOpt)
	// Double-ionization onset: the lowest final-state energy. Only intermediate
	// SIP states above this can decay by electron emission (open dicationic channel);
	// lower-lying outer-valence ionizations have none and must not contribute.
	st.dipThreshold = minEnergy(dipLines)
	return st, nil
}

// eesElectronCurve computes the electron-emission spectrum σ(ε)=∫ S_in(E) S_fin(E−ε)/N(E) dE
// from a SIP and DIP spectrum. It is the shared numeric core of -mode ees and the
// panel mode's panel (c). See runEES for the physics commentary.
func eesElectronCurve(sipSpec, dipSpec *spectrum, p eesCurveParams) (eesResult, error) {
	var res eesResult
	if len(sipSpec.Lines) == 0 || len(dipSpec.Lines) == 0 {
		return res, fmt.Errorf("electron-emission spectrum needs non-empty SIP and DIP spectra")
	}

	st, err := newEESSetup(sipSpec, dipSpec, p)
	if err != nil {
		return res, err
	}
	sipLines, dipLines, grid := st.sipLines, st.dipLines, st.grid
	dipOpt, sFinTot := st.dipOpt, st.sFinTot
	fwhmSIP, fwhmDIP := st.fwhmSIP, st.fwhmDIP
	sIn := ees.Envelope(sipLines, grid, st.sipOpt)

	// Final decay channels to split the electron spectrum into, one curve each
	// (canonical DIP order). -fin-channels restricts which channels are drawn
	// (comma-separated names or prefixes); empty = all.
	order := channelOrder(*dipSpec)
	if sel := matchChannels(p.finChannels, dipLines); len(sel) > 0 {
		var kept []string
		for _, ch := range order {
			if sel[ch] {
				kept = append(kept, ch)
			}
		}
		order = kept
	}
	if len(order) == 0 && p.decay == splitChannels {
		return res, fmt.Errorf("no DIP channels to plot (check -fin-channels)")
	}

	dipThreshold := st.dipThreshold

	// Electron kinetic-energy grid: 0 .. (max E_in − min E_fin), or -xrange.
	eLo, eHi := 0.0, maxEnergy(sipLines)-minEnergy(dipLines)
	if eHi <= 0 {
		eHi = maxEnergy(sipLines)
	}
	if p.xRange != "" {
		var err error
		eLo, eHi, err = parseRange(p.xRange)
		if err != nil {
			return res, err
		}
	}
	eGrid := linspace(eLo, eHi, p.points)

	// One partial electron spectrum per channel: its own broadened envelope is
	// the numerator, while N(E) stays the *total* DIP envelope so each channel
	// keeps its correct branching weight (the -fin-channels computation, run once
	// per channel).
	sigmas := make(map[string][]float64, len(order))
	if p.decay != splitChannels {
		sigmas, order = decaySigmas(sipSpec, dipSpec, st, eGrid, p.decay == splitDirectional)
		if sel := matchDecay(p.finChannels, order); sel != nil {
			var kept []string
			for _, ch := range order {
				if sel[ch] {
					kept = append(kept, ch)
				} else {
					delete(sigmas, ch)
				}
			}
			order = kept
		}
		if len(order) == 0 {
			return res, fmt.Errorf("no decay channels to plot (check -fin-channels)")
		}
	} else {
		for _, ch := range order {
			numOpt := dipOpt
			numOpt.Channels = map[string]bool{ch: true}
			sFinNum := ees.Envelope(dipLines, grid, numOpt)
			sigmas[ch] = ees.ElectronSpectrum(grid, sIn, sFinNum, sFinTot, eGrid, dipThreshold)
		}
	}

	// Relative normalisation shares one divisor across channels (tallest peak of
	// any channel = 1) so the channels keep their correct heights relative to one
	// another, unless -absolute is requested.
	if !p.absolute {
		norm := 0.0
		for _, s := range sigmas {
			if m := maxSlice(s); m > norm {
				norm = m
			}
		}
		if norm > 0 {
			for _, s := range sigmas {
				for i := range s {
					s[i] /= norm
				}
			}
		}
	}

	res = eesResult{eGrid: eGrid, sigmas: sigmas, order: order, eLo: eLo, eHi: eHi, fwhmSIP: fwhmSIP, fwhmDIP: fwhmDIP}
	return res, nil
}

// toEESLines converts the decoded JSON lines into the spectrum package's Line type.
// unresolvedChannel is adcgo's label for the share of a SIP state whose hole site the
// listed overlaps do not locate (spectrum.UnresolvedChannel); its lines carry no sites.
const unresolvedChannel = "vacancy site unresolved"

// unresolvedColor is the hue of the unresolved share: not a decay channel, so none of
// the three decay hues, and not the grey of the panels' broadened envelopes either.
func unresolvedColor() color.Color { return palette(3) }

// checkHoleSites reports whether spec is hole-resolved as -directional needs: every DIP
// line carries its two hole sites (n = 2); every SIP line carries its one hole site
// (n = 1) or none for the unresolved share, and at least one carries a site.
func checkHoleSites(spec *spectrum, n int, path string) error {
	located := false
	for _, l := range spec.Lines {
		if n == 1 && len(l.Sites) == 0 && l.Channel == unresolvedChannel {
			continue
		}
		located = true
		if len(l.Sites) != n {
			kind := "-sip"
			if n == 2 {
				kind = "-dip"
			}
			return fmt.Errorf("-directional: %s is not hole-resolved (a line carries %d hole sites, want %d); "+
				"write it with `adcgo -convert FILE %s -holes -mo SIDECAR -group ...`", path, len(l.Sites), n, kind)
		}
	}
	if !located {
		return fmt.Errorf("-directional: no line of %s locates its hole on a site", path)
	}
	return nil
}

// decayChannel names the decay of an initial vacancy on site x into a final state with
// holes on a and b, the labels adcgo's classifier uses for a known initial site:
//
//	a == b == x          Meitner-Auger@x   both final holes on the vacancy's site
//	x in {a, b}, a != b  ICD:x->y          one stays on x, one on the other site y
//	a == b != x          ETMD(2):x->a      both on one other site
//	x not in {a, b}      ETMD(3)@x         on two other sites
func decayChannel(x, a, b string) string {
	switch {
	case a == b && a == x:
		return "Meitner-Auger@" + x
	case a == b:
		return "ETMD(2):" + x + "->" + a
	case a == x:
		return "ICD:" + x + "->" + b
	case b == x:
		return "ICD:" + x + "->" + a
	default:
		return "ETMD(3)@" + x
	}
}

// mechanismOrder is the canonical order of the decay mechanisms.
var mechanismOrder = []string{"Meitner-Auger", "ICD", "ETMD(2)", "ETMD(3)"}

// decayMechanism is decayChannel without the direction: the mechanism by which a
// vacancy on x decays into a final state with holes on a and b.
func decayMechanism(x, a, b string) string {
	switch {
	case a == b && a == x:
		return "Meitner-Auger"
	case a == b:
		return "ETMD(2)"
	case a == x || b == x:
		return "ICD"
	default:
		return "ETMD(3)"
	}
}

// commonMechanism is the mechanism by which a vacancy on ANY of sites decays into holes
// on a and b, or "" when it depends on the site. In a two-site system a two-site final
// state is ICD wherever the vacancy was; a one-site final state never has one answer.
func commonMechanism(sites []string, a, b string) string {
	mech := ""
	for i, x := range sites {
		m := decayMechanism(x, a, b)
		if i > 0 && m != mech {
			return ""
		}
		mech = m
	}
	return mech
}

// holeSites lists the sites of a pair of hole-resolved spectra and the two hole sites
// of every DIP class. Sites are ordered as the DIP's one-site classes first appear (its
// canonical order), then any site only a two-site class or the SIP names.
func holeSites(sipSpec, dipSpec *spectrum) (sites []string, classSites map[string][2]string, classes []string) {
	classSites = map[string][2]string{}
	seen := map[string]bool{}
	addSite := func(s string) {
		if !seen[s] {
			seen[s] = true
			sites = append(sites, s)
		}
	}
	for _, l := range dipSpec.Lines {
		if _, ok := classSites[l.Channel]; !ok {
			classSites[l.Channel] = [2]string{l.Sites[0], l.Sites[1]}
		}
	}
	classes = channelOrder(*dipSpec)
	for _, f := range classes {
		if s := classSites[f]; s[0] == s[1] {
			addSite(s[0])
		}
	}
	for _, f := range classes {
		addSite(classSites[f][0])
		addSite(classSites[f][1])
	}
	for _, l := range sipSpec.Lines {
		if len(l.Sites) == 1 {
			addSite(l.Sites[0])
		}
	}
	return sites, classSites, classes
}

// sipSiteLines returns the SIP lines whose hole is on site x, or, for x == "", the
// unresolved lines that carry no site.
func sipSiteLines(sipSpec *spectrum, x string) []specLine {
	var out []specLine
	for _, l := range sipSpec.Lines {
		if (x == "" && len(l.Sites) == 0) || (x != "" && len(l.Sites) == 1 && l.Sites[0] == x) {
			out = append(out, l)
		}
	}
	return out
}

// decaySigmas splits the electron spectrum by initial-vacancy site x as well as by
// final-state hole class f:
//
//	sigma_{x,f}(eps) = ∫ dE  S_in^x(E) · S_f(E - eps) / N(E),
//
// where S_in^x is the envelope of the SIP sticks' share with the hole on x (adcgo -holes
// splits each state's pole strength over sites by a Mulliken analysis of its hole), S_f the
// DIP envelope of class f (A^-2 or A^-1 B^-1), and N(E) the cumulative TOTAL DIP envelope as
// in the undirected spectrum. Because the shares of a state sum to its pole strength, the
// curves sum to the undirected total.
//
// The pair (x, f) names the curve it adds to. directional keeps the direction
// (decayChannel: Meitner-Auger@A, ICD:A->B, ETMD(2):A->B, ETMD(3)@A); otherwise the
// directions of a mechanism are summed (decayMechanism: Meitner-Auger, ICD, ETMD(2),
// ETMD(3)).
//
// The direction is therefore the initial state's: where its vacancy actually sits. What
// the envelope model does not contain is any preference of a vacancy on x for final states
// that involve x; the final-state classes enter with their densities alone, as they do in
// the undirected spectrum.
//
// The SIP share adcgo could not locate (unresolvedChannel, no sites) is never given a
// direction: with directional it is one more curve, decaying into every final class.
// Summed over directions, its decay into a class whose mechanism does not depend on the
// site (commonMechanism: a two-site class of a two-site system is ICD either way) is that
// mechanism's; only the rest stays unresolved.
func decaySigmas(sipSpec, dipSpec *spectrum, st eesSetup, eGrid []float64, directional bool) (map[string][]float64, []string) {
	sites, classSites, classes := holeSites(sipSpec, dipSpec)

	finNum := make(map[string][]float64, len(classes))
	for _, f := range classes {
		opt := st.dipOpt
		opt.Channels = map[string]bool{f: true}
		finNum[f] = ees.Envelope(st.dipLines, st.grid, opt)
	}

	sigmas := map[string][]float64{}
	add := func(x string, name func(a, b string) string) {
		inLines := sipSiteLines(sipSpec, x)
		if len(inLines) == 0 {
			return
		}
		sIn := ees.Envelope(toEESLines(inLines), st.grid, st.sipOpt)
		for _, f := range classes {
			cs := classSites[f]
			sig := ees.ElectronSpectrum(st.grid, sIn, finNum[f], st.sFinTot, eGrid, st.dipThreshold)
			n := name(cs[0], cs[1])
			if acc, ok := sigmas[n]; ok {
				for i := range acc {
					acc[i] += sig[i]
				}
			} else {
				sigmas[n] = sig
			}
		}
	}
	add("", func(a, b string) string {
		if !directional {
			if m := commonMechanism(sites, a, b); m != "" {
				return m
			}
		}
		return unresolvedChannel
	})
	for _, x := range sites {
		add(x, func(a, b string) string {
			if directional {
				return decayChannel(x, a, b)
			}
			return decayMechanism(x, a, b)
		})
	}

	var order []string
	keep := func(name string) {
		if _, ok := sigmas[name]; ok {
			order = append(order, name)
		}
	}
	if directional {
		for _, x := range sites {
			keep("Meitner-Auger@" + x)
		}
		for _, x := range sites {
			for _, y := range sites {
				if y != x {
					keep("ICD:" + x + "->" + y)
				}
			}
		}
		for _, x := range sites {
			for _, y := range sites {
				if y != x {
					keep("ETMD(2):" + x + "->" + y)
				}
			}
		}
		for _, x := range sites {
			keep("ETMD(3)@" + x)
		}
	} else {
		for _, m := range mechanismOrder {
			keep(m)
		}
	}
	keep(unresolvedChannel)
	return sigmas, order
}

// vacancyFeed tabulates, for every site x, how strongly vacancies on x feed a final
// state at energy E_f through the electron-spectrum model:
//
//	P_x(E_f) = ∫ dE  S_in^x(E) · Φ((E - E_f)/σ) / N(E),
//
// which is sigma_{x,f}(eps) of decaySigmas for a single final state of unit weight,
// integrated over every electron energy eps >= 0 (Φ is the cumulative Gaussian of the
// DIP broadening σ; N(E) and the onset gate are those of ees.ElectronSpectrum). The
// ratios P_x / Σ P say what fraction of the decays into that state start with the
// vacancy on x. unres is the same for the SIP share whose site is unresolved. full is
// Σ P for a final state below every initial one (Φ = 1), the scale against which a
// state's feed is judged to be nothing but a Gaussian tail.
type vacancyFeed struct {
	grid   []float64
	sites  []string
	bySite map[string][]float64
	unres  []float64
	full   float64
}

func newVacancyFeed(sipSpec *spectrum, sites []string, st eesSetup) vacancyFeed {
	grid := st.grid
	n := len(grid)
	dE := grid[1] - grid[0]
	// The integrand's E-dependent factor, S_in(E)·dE/N(E), zero where the model is gated.
	open := make([]float64, n)
	run := 0.0
	for k := range grid {
		run += st.sFinTot[k] * dE
		if run > 1e-300 && (st.dipThreshold <= 0 || grid[k] >= st.dipThreshold) {
			open[k] = dE / run
		}
	}
	sigma := st.dipOpt.Sigma
	var full float64
	table := func(lines []specLine) []float64 {
		if len(lines) == 0 {
			return nil
		}
		sIn := ees.Envelope(toEESLines(lines), grid, st.sipOpt)
		for k := range grid {
			full += sIn[k] * open[k]
		}
		out := make([]float64, n)
		for m := range grid {
			var acc float64
			for k := range grid {
				if w := sIn[k] * open[k]; w != 0 {
					acc += w * 0.5 * math.Erfc((grid[m]-grid[k])/(sigma*math.Sqrt2))
				}
			}
			out[m] = acc
		}
		return out
	}
	f := vacancyFeed{grid: grid, sites: sites, bySite: map[string][]float64{}, unres: table(sipSiteLines(sipSpec, ""))}
	for _, x := range sites {
		f.bySite[x] = table(sipSiteLines(sipSpec, x))
	}
	f.full = full
	return f
}

// at linearly interpolates a feed table at energy e (0 outside the grid or for a nil
// table).
func (f vacancyFeed) at(tab []float64, e float64) float64 {
	if tab == nil {
		return 0
	}
	n := len(f.grid)
	pos := (e - f.grid[0]) / (f.grid[1] - f.grid[0])
	if pos < 0 || pos > float64(n-1) {
		return 0
	}
	i := int(pos)
	if i >= n-1 {
		return tab[n-1]
	}
	frac := pos - float64(i)
	return tab[i]*(1-frac) + tab[i+1]*frac
}

// mechanismSticks relabels hole-resolved DIP lines by decay mechanism for panel (b). A
// final state does not record where the initial vacancy was, so a stick with both holes
// on A is Meitner-Auger for a vacancy on A and ETMD(2) for one elsewhere. Each stick is
// therefore divided among the mechanisms in proportion to the vacancies that feed it
// (vacancyFeed): the part fed from A is Meitner-Auger, the part fed from B ETMD(2).
// Where the mechanism does not depend on the vacancy's site (commonMechanism) the whole
// stick is that mechanism's.
//
// What cannot be assigned stays unresolvedChannel: the part fed by SIP intensity whose
// site adcgo could not locate, and a state no SIP intensity lies above. The parts of
// a stick sum to its intensity, so the panel's envelope is unchanged.
func mechanismSticks(lines []specLine, sites []string, feed vacancyFeed) ([]specLine, []string) {
	var out []specLine
	present := map[string]bool{}
	emit := func(l specLine, ch string, w float64) {
		if w <= 0 {
			return
		}
		l.Intensity, l.Channel = w, ch
		out = append(out, l)
		present[ch] = true
	}
	for _, l := range lines {
		a, b := l.Sites[0], l.Sites[1]
		if m := commonMechanism(sites, a, b); m != "" {
			emit(l, m, l.Intensity)
			continue
		}
		pu := feed.at(feed.unres, l.Energy)
		total := pu
		byMech := map[string]float64{}
		for _, x := range sites {
			px := feed.at(feed.bySite[x], l.Energy)
			byMech[decayMechanism(x, a, b)] += px
			total += px
		}
		// Fed by nothing but the far tail of the broadening: no initial state lies
		// above this one, so no ratio of tails is taken for a mechanism.
		if total <= 1e-6*feed.full {
			emit(l, unresolvedChannel, l.Intensity)
			continue
		}
		for _, m := range mechanismOrder {
			emit(l, m, l.Intensity*byMech[m]/total)
		}
		emit(l, unresolvedChannel, l.Intensity*pu/total)
	}
	var order []string
	for _, m := range append(append([]string{}, mechanismOrder...), unresolvedChannel) {
		if present[m] {
			order = append(order, m)
		}
	}
	return out, order
}

// matchDecay selects the decay channels named by a -fin-channels spec (names or prefixes,
// comma-separated); nil when the spec is empty.
func matchDecay(spec string, names []string) map[string]bool {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil
	}
	sel := map[string]bool{}
	for _, t := range strings.Split(spec, ",") {
		if t = strings.TrimSpace(t); t == "" {
			continue
		}
		for _, n := range names {
			if n == t || strings.HasPrefix(n, t) {
				sel[n] = true
			}
		}
	}
	return sel
}

func toEESLines(lines []specLine) []ees.Line {
	out := make([]ees.Line, len(lines))
	for i, l := range lines {
		out[i] = ees.Line{Energy: l.Energy, Intensity: l.Intensity, Channel: l.Channel, Spin: l.Spin}
	}
	return out
}

// matchChannels turns the -fin-channels spec (comma-separated names or prefixes)
// into the set of DIP channel names to keep. An empty spec returns nil (all).
func matchChannels(spec string, lines []ees.Line) map[string]bool {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil
	}
	var tokens []string
	for _, t := range strings.Split(spec, ",") {
		if t = strings.TrimSpace(t); t != "" {
			tokens = append(tokens, t)
		}
	}
	sel := map[string]bool{}
	for _, l := range lines {
		for _, t := range tokens {
			if l.Channel == t || strings.HasPrefix(l.Channel, t) {
				sel[l.Channel] = true
				break
			}
		}
	}
	return sel
}

// linspace returns n points evenly spaced over [lo, hi].
func linspace(lo, hi float64, n int) []float64 {
	if n < 2 {
		return []float64{lo}
	}
	g := make([]float64, n)
	for i := range g {
		g[i] = lo + (hi-lo)*float64(i)/float64(n-1)
	}
	return g
}

func maxSlice(xs []float64) float64 {
	m := 0.0
	for _, x := range xs {
		if x > m {
			m = x
		}
	}
	return m
}

func maxEnergy(lines []ees.Line) float64 {
	m := math.Inf(-1)
	for _, l := range lines {
		m = math.Max(m, l.Energy)
	}
	return m
}

func minEnergy(lines []ees.Line) float64 {
	m := math.Inf(1)
	for _, l := range lines {
		m = math.Min(m, l.Energy)
	}
	return m
}

// broaden sums Gaussian-broadened sticks for each channel in order onto grid.
// When spinWeight is true, singlet sticks (Spin == 1) are scaled by ratio.
// Lines whose channel is not in order are skipped (channelOrder guarantees all
// present channels are listed, so this only guards against malformed input).
func broaden(lines []specLine, order []string, grid []float64, sigma float64,
	spinWeight bool, ratio float64) map[string][]float64 {
	curves := make(map[string][]float64, len(order))
	for _, ch := range order {
		curves[ch] = make([]float64, len(grid))
	}
	twoSigma2 := 2 * sigma * sigma
	for _, l := range lines {
		dst, ok := curves[l.Channel]
		if !ok {
			continue
		}
		w := l.Intensity
		if spinWeight && l.Spin == 1 {
			w *= ratio
		}
		for i, e := range grid {
			d := e - l.Energy
			dst[i] += w * math.Exp(-d*d/twoSigma2)
		}
	}
	return curves
}

// maxCurve returns the largest value across all channel curves (0 if empty).
func maxCurve(curves map[string][]float64) float64 {
	max := 0.0
	for _, ys := range curves {
		for _, y := range ys {
			if y > max {
				max = y
			}
		}
	}
	return max
}

// channelOrder returns the channels to plot: meta.channels first (canonical
// order), then any extra channel names found only in the lines, sorted.
// collapseChannels folds every channel of a spectrum into one series called
// name: a state's channel-resolved intensities sum to its total two-hole weight,
// so the result is the bare DIP/SIP spectrum with the decay-channel decomposition
// dropped. That is what a code-against-code overlay wants -- the decomposition
// would otherwise repeat the same comparison once per channel, in colours that
// the -exp overlay has to share (and so hide behind).
func collapseChannels(s *spectrum, name string) {
	idx := map[string]int{}
	var out []specLine
	for _, l := range s.Lines {
		key := l.StateRef
		if key == "" {
			key = fmt.Sprintf("%g/%d", l.Energy, l.Spin)
		}
		if i, ok := idx[key]; ok {
			out[i].Intensity += l.Intensity
			continue
		}
		idx[key] = len(out)
		l.Channel = name
		out = append(out, l)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Energy < out[j].Energy })
	s.Lines = out
	s.Channels = []string{name}
}

func channelOrder(spec spectrum) []string {
	seen := map[string]bool{}
	var order []string
	for _, ch := range spec.Channels {
		if !seen[ch] {
			seen[ch] = true
			order = append(order, ch)
		}
	}
	var extra []string
	for _, l := range spec.Lines {
		if !seen[l.Channel] {
			seen[l.Channel] = true
			extra = append(extra, l.Channel)
		}
	}
	sort.Strings(extra)
	return append(order, extra...)
}

// parseRange parses an X-axis window like "30-100" or "30.5-100" into (lo, hi).
// A leading minus on the low bound (e.g. "-5-10") is supported by splitting on
// the last '-' that is not at the start.
func parseRange(s string) (float64, float64, error) {
	s = strings.TrimSpace(s)
	sep := strings.LastIndex(s, "-")
	if sep <= 0 {
		return 0, 0, fmt.Errorf("invalid -xrange %q: want LO-HI, e.g. 30-100", s)
	}
	lo, err := strconv.ParseFloat(strings.TrimSpace(s[:sep]), 64)
	if err != nil {
		return 0, 0, fmt.Errorf("invalid -xrange %q: %w", s, err)
	}
	hi, err := strconv.ParseFloat(strings.TrimSpace(s[sep+1:]), 64)
	if err != nil {
		return 0, 0, fmt.Errorf("invalid -xrange %q: %w", s, err)
	}
	if lo >= hi {
		return 0, 0, fmt.Errorf("invalid -xrange %q: LO must be < HI", s)
	}
	return lo, hi, nil
}

// stem3 is one stick: a vertical bar at energy x rising to height y, in its
// channel's colour (dashes set only for the experimental overlay).
type stem3 struct {
	x, y   float64
	color  color.Color
	dashes []vg.Length
}

// stemPlot draws a stick (stem) spectrum: a vertical line from the baseline
// (y=0) up to each stick's height, all at one fixed width. It implements
// plot.Plotter and plot.DataRanger; legend entries are added separately via
// stemThumb so each channel appears once.
//
// Sticks are drawn tallest first, so where several channels carry a stick at the
// same eigenvalue (same x and width) the shorter ones are painted last and stay
// visible instead of being hidden behind a taller stick of another channel.
//
// xlo/xhi bound the plotted window: sticks outside it are clipped away when
// drawn, and DataRange ignores them, so a tall line just off-screen cannot
// stretch the Y axis and flatten everything the window does show.
type stemPlot struct {
	sticks   []stem3
	width    vg.Length
	xlo, xhi float64
}

// newStemPlot returns an empty stick plotter drawing at the given width over the
// window [xlo, xhi].
func newStemPlot(width vg.Length, xlo, xhi float64) *stemPlot {
	return &stemPlot{width: width, xlo: xlo, xhi: xhi}
}

// inWindow reports whether stick st falls inside the plotted window.
func (s *stemPlot) inWindow(st stem3) bool { return st.x >= s.xlo && st.x <= s.xhi }

func (s *stemPlot) Plot(c draw.Canvas, plt *plot.Plot) {
	trX, trY := plt.Transforms(&c)
	y0 := trY(0)
	order := make([]int, len(s.sticks))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool {
		return s.sticks[order[a]].y > s.sticks[order[b]].y
	})
	for _, idx := range order {
		st := s.sticks[idx]
		if !s.inWindow(st) {
			continue
		}
		x := trX(st.x)
		sty := draw.LineStyle{Color: st.color, Width: s.width, Dashes: st.dashes}
		c.StrokeLine2(sty, x, y0, x, trY(st.y))
	}
}

// DataRange reports the span of the sticks inside the plotted window, pinning the
// lower Y bound to the baseline so the stems are always drawn from zero. With no
// stick in the window it falls back to the window itself, leaving the axes to any
// other plotter (e.g. an -overlay-broadened curve).
func (s *stemPlot) DataRange() (xmin, xmax, ymin, ymax float64) {
	xmin, ymin = math.Inf(1), 0
	xmax, ymax = math.Inf(-1), 0
	for _, st := range s.sticks {
		if !s.inWindow(st) {
			continue
		}
		xmin = math.Min(xmin, st.x)
		xmax = math.Max(xmax, st.x)
		ymax = math.Max(ymax, st.y)
	}
	if xmin > xmax {
		xmin, xmax = s.xlo, s.xhi
	}
	return
}

// stemThumb is a one-channel legend swatch: a short horizontal line in the
// channel's colour and stick width (dashed for the experimental overlay).
type stemThumb struct {
	color  color.Color
	width  vg.Length
	dashes []vg.Length
}

func (t stemThumb) Thumbnail(c *draw.Canvas) {
	sty := draw.LineStyle{Color: t.color, Width: t.width, Dashes: t.dashes}
	y := c.Center().Y
	c.StrokeLine2(sty, c.Min.X, y, c.Max.X, y)
}

// stickHeights groups stick intensities by channel as (energy, height) points,
// scaling singlet sticks by ratio when spinWeight is set. Lines whose channel is
// not in order are skipped (channelOrder lists every present channel).
func stickHeights(lines []specLine, order []string, spinWeight bool, ratio float64) map[string]plotter.XYs {
	want := make(map[string]bool, len(order))
	for _, ch := range order {
		want[ch] = true
	}
	m := make(map[string]plotter.XYs, len(order))
	for _, l := range lines {
		if !want[l.Channel] {
			continue
		}
		w := l.Intensity
		if spinWeight && l.Spin == 1 {
			w *= ratio
		}
		m[l.Channel] = append(m[l.Channel], plotter.XY{X: l.Energy, Y: w})
	}
	return m
}

// maxXYIn returns the largest Y across all channels' sticks whose energy lies in
// [lo, hi], i.e. the tallest stick actually drawn in the plotted window (0 if
// none).
func maxXYIn(sticks map[string]plotter.XYs, lo, hi float64) float64 {
	max := 0.0
	for _, xys := range sticks {
		for _, pt := range xys {
			if pt.X >= lo && pt.X <= hi && pt.Y > max {
				max = pt.Y
			}
		}
	}
	return max
}

func asXYs(x, y []float64) plotter.XYs {
	pts := make(plotter.XYs, len(x))
	for i := range x {
		pts[i].X = x[i]
		pts[i].Y = y[i]
	}
	return pts
}

// tableauColors is the default 6-colour palette (Tableau/matplotlib-inspired).
var tableauColors = []color.Color{
	color.RGBA{R: 0xff, G: 0x7f, B: 0x0e, A: 0xff}, // orange
	color.RGBA{R: 0x1f, G: 0x77, B: 0xb4, A: 0xff}, // blue
	color.RGBA{R: 0x2c, G: 0xa0, B: 0x2c, A: 0xff}, // green
	color.RGBA{R: 0x94, G: 0x67, B: 0xbd, A: 0xff}, // purple
	color.RGBA{R: 0x8c, G: 0x56, B: 0x4b, A: 0xff}, // brown
	color.RGBA{R: 0xd6, G: 0x27, B: 0x28, A: 0xff}, // red
}

// okabeItoColors is the Okabe–Ito colour-blind-safe palette (the black entry is
// dropped so every channel keeps a distinct hue against the white background).
var okabeItoColors = []color.Color{
	color.RGBA{R: 0xe6, G: 0x9f, B: 0x00, A: 0xff}, // orange
	color.RGBA{R: 0x56, G: 0xb4, B: 0xe9, A: 0xff}, // sky blue
	color.RGBA{R: 0x00, G: 0x9e, B: 0x73, A: 0xff}, // bluish green
	color.RGBA{R: 0xf0, G: 0xe4, B: 0x42, A: 0xff}, // yellow
	color.RGBA{R: 0x00, G: 0x72, B: 0xb2, A: 0xff}, // blue
	color.RGBA{R: 0xd5, G: 0x5e, B: 0x00, A: 0xff}, // vermillion
	color.RGBA{R: 0xcc, G: 0x79, B: 0xa7, A: 0xff}, // reddish purple
}

// activePalette is the palette palette() indexes into; -colorblind swaps it for
// okabeItoColors at the start of each run path.
var activePalette = tableauColors

// overlayColor is the neutral hue for the -overlay-broadened total envelope. It
// is deliberately channel-agnostic (a dark grey) so the single summed curve does
// not read as belonging to any one channel/group.
var overlayColor color.Color = color.RGBA{R: 0x80, G: 0x80, B: 0x80, A: 0xff}

// palette returns a distinguishable colour for channel i. The first
// len(activePalette) channels take the curated palette (Tableau, or Okabe–Ito
// under -colorblind); any further channel gets an algorithmically generated
// colour (genColor) so the palette never runs out and never repeats a curated
// hue.
func palette(i int) color.Color {
	if i < len(activePalette) {
		return activePalette[i]
	}
	return genColor(i - len(activePalette))
}

// channelFamily maps a decay-channel label to its family, so every Meitner-Auger /
// ICD / ETMD subchannel shares one family hue. An unrecognised label is its own
// family. Spectra written before the rename label the local channel "Auger@A";
// they map onto the same family.
func channelFamily(ch string) string {
	switch {
	case strings.HasPrefix(ch, "Meitner-Auger"), strings.HasPrefix(ch, "Auger"):
		return "Meitner-Auger"
	case strings.HasPrefix(ch, "ICD"):
		return "ICD"
	case strings.HasPrefix(ch, "ETMD"):
		return "ETMD"
	default:
		return ch
	}
}

// familyChannels collapses each line's decay channel onto its FAMILY -- Meitner-Auger, ICD or
// ETMD -- and returns the relabelled lines with the families in canonical order.
//
// `adcgo -convert -dip -spectrum -mo` classifies per ATOM PAIR, so a naphthalene dimer
// comes out with dozens of channels (Meitner-Auger@C1, ICD:C1->C2 ... ICD:C1->H16,
// ETMD(2):C1->C2 ... ETMD(3)@C1).
// That is the right granularity for the data and the wrong one for a figure: the shared
// key alone grows to 38 entries and buries the panels. Collapsing to the family keeps the
// decay mechanism, which is what the panel is read for, and keeps the key at three rows
// in the canonical hues (Meitner-Auger orange, ICD blue, ETMD green).
func familyChannels(lines []specLine) ([]specLine, []string) {
	rank := map[string]int{"Meitner-Auger": 0, "ICD": 1, "ETMD": 2}
	seen := map[string]bool{}
	var fams []string
	out := make([]specLine, len(lines))
	for i, l := range lines {
		fam := channelFamily(l.Channel)
		if !seen[fam] {
			seen[fam] = true
			fams = append(fams, fam)
		}
		l.Channel = fam
		out[i] = l
	}
	sort.SliceStable(fams, func(a, b int) bool {
		ra, oka := rank[fams[a]]
		rb, okb := rank[fams[b]]
		if oka != okb {
			return oka // a known family sorts before an unknown one
		}
		if oka && okb {
			return ra < rb
		}
		return false // unknown families keep their first-appearance order
	})
	return out, fams
}

// symmetryChannels relabels each line's channel with the irrep it belongs to, and
// returns the relabelled lines plus the channel order sorted by irrep.
//
// This is what makes -panel-sym work on a -bare spectrum. `adcgo -convert -bare` emits
// one stick per state in a single "states" channel, so panels (a)/(b) have nothing to
// group by -- but every line still carries its irrep, which is the physically meaningful
// decomposition for a symmetric system.
//
// SPIN IS DELIBERATELY NOT PART OF THE GROUPING. A DIP spectrum is solved in four sectors
// (singlet/triplet x A/B), but splitting the plot on spin as well doubles the colours for
// a distinction the figure is not about, and leaves none for the decay channels in panel
// (c). Grouping on the irrep alone means an irrep is ONE colour everywhere -- the same in
// (a) and (b), since neither panel subdivides it -- so SIP and DIP read as the same
// symmetry decomposition rather than two unrelated colourings. Spin still governs the
// intensity weighting (-spin-weight), which is per line and independent of the channel.
//
// irrepNames optionally supplies Mulliken labels in irrep order; a spectrum JSON does
// not record the point group, so without them the groups are named "irrep N" rather
// than guessed at.
func symmetryChannels(lines []specLine, irrepNames []string) ([]specLine, []string) {
	irrepName := func(i int) string {
		if i >= 1 && i <= len(irrepNames) {
			return irrepNames[i-1]
		}
		return fmt.Sprintf("irrep %d", i)
	}
	seen := map[int]string{}
	var irreps []int
	out := make([]specLine, len(lines))
	for i, l := range lines {
		if _, ok := seen[l.Irrep]; !ok {
			seen[l.Irrep] = irrepName(l.Irrep)
			irreps = append(irreps, l.Irrep)
		}
		l.Channel = seen[l.Irrep]
		out[i] = l
	}
	sort.Ints(irreps)
	order := make([]string, len(irreps))
	for i, ir := range irreps {
		order[i] = seen[ir]
	}
	return out, order
}

// parseIrrepLabels splits the -irrep-labels spec into names in irrep order.
func parseIrrepLabels(spec string) []string {
	if strings.TrimSpace(spec) == "" {
		return nil
	}
	var out []string
	for _, t := range strings.Split(spec, ",") {
		out = append(out, strings.TrimSpace(t))
	}
	return out
}

// dipChannelColors assigns each DIP decay channel a colour: the family hue
// (Meitner-Auger=orange, ICD=blue, ETMD=green — the first three palette slots) with a
// family's subchannels rendered as distinct shades of that hue, so e.g. ICD to
// two neighbours are two blues. A single-member family (the one-neighbour case)
// gets the exact family colour, keeping the 2-body Meitner-Auger/ICD/ETMD scheme intact.
// Unrecognised families take further palette slots past green.
func dipChannelColors(order []string) map[string]color.Color {
	return channelColorsBy(order, channelFamily)
}

// familyBases assigns each family in order its base hue: Meitner-Auger/ICD/ETMD are pinned to
// the first three palette slots so a decay channel keeps its canonical colour wherever
// it appears, and any other family takes the next free slot in order of first
// appearance. Returns the per-family colour and the family order.
func familyBases(order []string, family func(string) string) (map[string]color.Color, []string) {
	famBase := map[string]int{"Meitner-Auger": 0, "ICD": 1, "ETMD": 2}
	next := len(famBase)
	out := map[string]color.Color{}
	var famOrder []string
	for _, ch := range order {
		fam := family(ch)
		if _, seen := out[fam]; seen {
			continue
		}
		base, ok := famBase[fam]
		if !ok {
			base = next
			next++
		}
		out[fam] = palette(base)
		famOrder = append(famOrder, fam)
	}
	return out, famOrder
}

// shadeByFamily spreads each family's members across tints of that family's hue, so a
// family of one keeps the exact hue and a family of several stays recognisably one
// colour. bases supplies the hues, normally from familyBases over a wider channel list
// than order, which is how panels (a) and (b) agree on what colour an irrep is.
func shadeByFamily(order []string, family func(string) string, bases map[string]color.Color) map[string]color.Color {
	members := map[string][]string{}
	var famOrder []string
	for _, ch := range order {
		fam := family(ch)
		if _, ok := members[fam]; !ok {
			famOrder = append(famOrder, fam)
		}
		members[fam] = append(members[fam], ch)
	}
	out := make(map[string]color.Color, len(order))
	for _, fam := range famOrder {
		mem := members[fam]
		for k, ch := range mem {
			out[ch] = shadeColor(bases[fam], k, len(mem))
		}
	}
	return out
}

// channelColorsBy is familyBases followed by shadeByFamily over the same list.
func channelColorsBy(order []string, family func(string) string) map[string]color.Color {
	bases, _ := familyBases(order, family)
	return shadeByFamily(order, family, bases)
}

// shadeColor returns the k-th of n tints of base: the same hue spread across a
// band of lightness (darker → lighter). n<=1 returns base unchanged.
func shadeColor(base color.Color, k, n int) color.Color {
	if n <= 1 {
		return base
	}
	const span = 0.34 // max darken/lighten fraction at the band ends
	off := -span + 2*span*float64(k)/float64(n-1)
	r, g, b, a := base.RGBA() // 16-bit, premultiplied-alpha-free for opaque swatches
	adj := func(v uint32) uint8 {
		f := float64(v >> 8)
		if off >= 0 {
			f += (255 - f) * off // lighten toward white
		} else {
			f *= 1 + off // darken toward black
		}
		switch {
		case f < 0:
			f = 0
		case f > 255:
			f = 255
		}
		return uint8(f + 0.5)
	}
	return color.RGBA{R: adj(r), G: adj(g), B: adj(b), A: uint8(a >> 8)}
}

// genColor synthesises distinct colours for index n = 0, 1, 2, … by walking the
// hue circle in golden-angle (~137.5°) steps so successive colours are spread as
// far apart as possible, while cycling saturation/value so even same-hue repeats
// (after many channels) stay distinguishable.
func genColor(n int) color.Color {
	const golden = 0.61803398875 // golden-ratio conjugate, in turns
	hue := math.Mod(float64(n)*golden, 1)
	sat := 0.65 + 0.20*float64(n%2)     // alternate 0.65 / 0.85
	val := 0.95 - 0.15*float64((n/2)%2) // alternate 0.95 / 0.80
	r, g, b := hsvToRGB(hue, sat, val)
	return color.RGBA{R: r, G: g, B: b, A: 0xff}
}

// hsvToRGB converts an HSV colour (h, s, v each in [0,1]) to 8-bit RGB.
func hsvToRGB(h, s, v float64) (uint8, uint8, uint8) {
	i := math.Floor(h * 6)
	f := h*6 - i
	p := v * (1 - s)
	q := v * (1 - f*s)
	t := v * (1 - (1-f)*s)
	var r, g, b float64
	switch int(i) % 6 {
	case 0:
		r, g, b = v, t, p
	case 1:
		r, g, b = q, v, p
	case 2:
		r, g, b = p, v, t
	case 3:
		r, g, b = p, q, v
	case 4:
		r, g, b = t, p, v
	case 5:
		r, g, b = v, p, q
	}
	return uint8(r * 255), uint8(g * 255), uint8(b * 255)
}
