# ADCgo

An exact, hardware-accelerated **ADC(n) ionization** solver in Go.

Developed by Leia Wertebach (Meyer) & Alexander Kuleff. Derived from theADCcode of TC Group Heidelberg.

ADCgo builds and diagonalizes the algebraic-diagrammatic-construction secular problem
for electron removal *exactly* — no reduced-scaling truncations — and reaches larger
systems through acceleration (multicore OpenBLAS, GPU block-Lanczos via **hipBLAS** on
AMD and **cuBLAS** on NVIDIA — and, at very large scale, one sector row-partitioned across
a whole node's GPUs over NVLink, tested to 8×H200) rather than approximation. SCF and molecular integrals are
delegated: ADCgo ingests a standard **FCIDUMP** (e.g. from pyscf) plus an optional MO
sidecar for the properties that FCIDUMP does not carry (populations, dipoles).

The solver is one CLI, `cmd/adcgo`: the method is chosen by flags; output is JSON on
stdout (or `-out FILE`). A companion CLI, `cmd/plotspec`, renders that JSON to a figure
(PNG/SVG/PDF) — decay-channel, single-ionization, and transition-dipole spectra. See
[Plotting](#plotting).

## Install

New to Go? It compiles to a single binary; no runtime or virtualenv is needed.

**1. Install Go 1.26 or newer** (check with `go version`; skip if it is already new enough).

```sh
# Linux x86-64; other platforms: https://go.dev/dl
curl -LO https://go.dev/dl/go1.26.5.linux-amd64.tar.gz
mkdir -p ~/.local && tar -C ~/.local -xzf go1.26.5.linux-amd64.tar.gz
echo 'export PATH=$HOME/.local/go/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
go version
```

**2. Get the code and build.** Go downloads the dependencies on the first build (needs internet).

```sh
git clone https://github.com/leiaSQ/ADCgo.git
cd ADCgo
go build -o adcgo ./cmd/adcgo          # the solver
go build -o plotspec ./cmd/plotspec    # optional: JSON -> PNG/SVG/PDF
```

- `go run ./cmd/adcgo ARGS` compiles and runs in one step; the examples below use it.
- `./adcgo -h` lists the flags; `./adcgo -h topics` the help topics.
- Pure-Go by default. For OpenBLAS, CUDA or HIP see [Backends](#backends).

**3. Optional: Python + pyscf**, only to make FCIDUMPs for your own molecules
(`scripts/fixtures/`, `scripts/fcidump/`). The water example below is already in `testdata/`.

```sh
pip install pyscf numpy
```

## Quick start

```sh
# 1. Sanity: reconstructed HF + MP2 energies from the FCIDUMP.
./adcgo -fcidump testdata/h2o.fcidump

# 2. Single ionization, IP-ADC(3), one sector per irrep.
./adcgo -fcidump testdata/h2o.fcidump -sip -order 3 -sym all -out sip.json

# 3. Per-orbital stick spectrum, rendered to a PNG.
./adcgo -fcidump testdata/h2o.fcidump -sip -order 3 -sym all -spectrum -out spec.json
./plotspec -in spec.json -out spec.png -fwhm 1.0
```

## What it computes

| Capability | Method | Flags |
|---|---|---|
| Double ionization | DIP-ADC(2) | `-dip` |
| Single ionization | non-Dyson IP-ADC(2) / IP-ADC(3) | `-sip -order 2\|3` |
| Core single ionization | CVS Dyson IP-ADC(4) | `-sip -order 4 -core` |
| Meitner-Auger / ICD / ETMD spectrum | decay-channel classification | `-spectrum` |
| Decay widths and lifetimes | Fano-ADC(2)x / ADC(2,2) with Stieltjes imaging | `-fano` |
| Transition dipoles | RASSI-like ion→ion emission, Dyson photoionization, core→valence X-ray emission | `-tdm` |

## Methods

### Double ionization — DIP-ADC(2)

Dication states: energies, pole strengths, leading two-hole configurations, and — with
the `-mo` sidecar — atom-resolved two-hole populations (Tarantelli U-transform). One
sector per point-group irrep and spin.

```sh
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -dip \
    -mo testdata/h2o.mo.json -solver lanczos -spin both -sym all
```

### Single ionization — IP-ADC(2) / IP-ADC(3)

Cation (doublet) states: ionization energies, spectroscopic factors, per-orbital
one-hole overlaps. `-order 2` is the reference's extended ADC(2); `-order 3` is the
non-Dyson IP-ADC(3) (1h main / 2h1p satellite).

```sh
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -sip -order 3 -sym all
```

### Core ionization — CVS Dyson IP-ADC(4)

`-order 4` is core-valence-separated Dyson ADC(4); it requires `-core` naming the
occupied core orbital(s) (0-based). Only the core orbital's irrep has a main block, so
pin it with `-sym`.

```sh
# O 1s of water (orbital 0, a1 sector)
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -sip -order 4 -core 0 -sym 0
```

The bare core diagonal is Koopmans-level; use the solver as-is for relative core-state
structure, not absolute core binding energies.

### Decay-channel spectrum — Meitner-Auger / ICD / ETMD

Solve and classify in one pass, emitting a stick-spectrum JSON (rendered by
[`cmd/plotspec`](#plotting)). DIP needs `-mo` (channels are built from atom-resolved populations).
`-init-atom` picks the core-ionized site; `-group NAME=col,~col` defines composite or
passive sites (a bare `-group` opens an interactive prompt). Channels relative to the initial
site A: `Meitner-Auger@A`, `ICD:A->B`, `ETMD(2):A->B`, `ETMD(3)@A`.

A DIP final state does not record where the initial vacancy was, so those labels assume it is on
`-init-atom`. For decay in both directions use `-holes` instead (needs `-mo`):

- DIP: each final state split by where its two holes sit, `A^-2` or `A^-1 B^-1`. No initial site assumed.
- SIP: each state split by where its hole sits, `A^-1`, from a Mulliken analysis of its main-space
  overlaps. Overlaps below `-coeff-thresh` are not listed, so their share is `vacancy site unresolved`.
  A threshold c hides at most nocc·c²·100/ps of a state: at 55 occupied orbitals and `-ps-thresh 1`,
  0.1 can hide whole states, 0.001 at most 0.55% of one.
- `plotspec -mode panel` pairs the two: a vacancy on A decaying to `A^-1 B^-1` is ICD, to `A^-2`
  Meitner-Auger, to `B^-2` ETMD(2). Panel (c) shows the mechanisms summed over directions; with
  `-directional` one curve per direction (`ICD:A->B`, `ETMD(2):A->B`, ...) and a key per panel.
- Panel (b) divides each DIP stick among the mechanisms by where the vacancies that feed it sit:
  the part of an `A^-2` stick fed from A is Meitner-Auger, the part fed from B is ETMD(2).
- What cannot be assigned (unresolved vacancies, final states above every SIP state) is one
  `vacancy site unresolved` curve in panel (c) and draws no sticks.
- Colours: Meitner-Auger orange, ICD blue, ETMD green, one shade per initial site (darkest first).

```sh
go run ./cmd/adcgo -fcidump testdata/h2o_dzp.fcidump -dip -mo testdata/h2o_dzp.mo.json \
    -solver dense -sym all -spectrum -init-atom O

# treat both H as a passive "water" site: only Meitner-Auger@wat survives
go run ./cmd/adcgo -fcidump testdata/h2o_dzp.fcidump -dip -mo testdata/h2o_dzp.mo.json \
    -solver dense -sym all -spectrum -group "wat=O,~H1,~H2" -init-atom wat

# hole-resolved DIP and SIP, then the direction-resolved panel
go run ./cmd/adcgo -convert run.dip.json -dip -holes -mo run.mo.json -group="A=..." -group="B=..." -out dip.holes.json
go run ./cmd/adcgo -convert run.sip.json -sip -holes -mo run.mo.json -group="A=..." -group="B=..." -out sip.holes.json
go run ./cmd/plotspec -mode panel -directional -sip sip.holes.json -dip dip.holes.json -out panel.pdf
```

### Decay widths and lifetimes — `-fano`

> **[`docs/fano.md`](docs/fano.md) is the full reference**: basis requirements, how to tell
> whether a width is converged, and the `-dip` / `-khci` families.

Γ and τ = ℏ/Γ for a chosen vacancy, by the Fano/Feshbach method with Stieltjes imaging
([Kolorenč & Averbukh, *J. Chem. Phys.* **152**, 214107 (2020)](https://doi.org/10.1063/5.0007912)).
`-sip -order 2` is Fano-ADC(2)x; `-order 22 -adc22 f` is ADC(2,2), which also describes
second-order decay (double Auger, double ICD). `-mo` adds partial widths per channel.

```sh
# Ne+ (1s^-1) Auger width
go run ./cmd/adcgo -fcidump ne.fcidump -sip -order 22 -adc22 f -fano -fano-init 0 \
    -sym all -solver lanczos -matfree on
```

The basis must reach E_Φ: a 2h1p continuum that stops below the vacancy energy gives no width
at all (Ne 1s needs aug-cc-pVQZ or larger). Check the **coupled channels** and **sum-rule
residual** lines in the log before trusting Γ.

### Transition dipole moments — `-tdm` (`-rassi`)

RASSI-like transition properties along the ICD decay chain, from a single-ionization run.
Requires `-sip` and a `-mo` sidecar carrying dipole integrals. Emits three sections:

- **`emissions`** — ion→ion radiative transitions within a sector (μ, oscillator
  strength *f*, Einstein *A* in s⁻¹). Within one sector only the totally-symmetric dipole
  component connects states.
- **`photoionization`** — each cation state's Dyson orbital contracted with the dipole
  integrals into an L² photoionization pseudo-spectrum μ(ε_a), one channel per virtual
  orbital (the ejected-electron proxy). Discrete strengths; a smooth σ_ion(ω) needs
  Stieltjes imaging (future work).
- **`cross_emissions`** — for `-order 4`, core→valence X-ray emission between the CVS core
  sector and companion plain-ADC(3) valence sectors. Each row reports the state overlap
  `overlap`, which is 0 (and the moment gauge-independent) across different irreps.

```sh
# ion->ion emission + per-state Dyson photoionization
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -sip -order 3 \
    -mo testdata/h2o.mo.json -solver dense -tdm

# CVS run: adds core->valence X-ray emission (O 1s -> outer valence ~522 eV for H2O)
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -sip -order 4 -core 0 -sym 0 \
    -mo testdata/h2o.mo.json -solver dense -tdm
```

## Solvers

Every method above builds the same real-symmetric secular matrix; `-solver` only chooses
how it is diagonalized. All three return identical energies and pole strengths on the
states they resolve — pick by problem size and how much of the spectrum you need.

### `-solver dense`

Forms the full matrix and diagonalizes it directly (LAPACK `dsyev`). Exact and returns
every state, but is O(N³) time / O(N²) memory — use it for small sectors, validation, and
as the correctness oracle for the other two. Default for the examples above.

### `-solver lanczos` (default)

Matrix-free **block-Lanczos**: builds a Krylov subspace from the main-block start vectors
and Rayleigh–Ritz-projects onto it, never storing the matrix. It sweeps the *whole*
ionization band at once, so it is the right tool for a broad spectrum (Auger/ICD, full DIP
band). `-blocks N` sets the subspace size (`N` × main-block, == theADCcode's `iter N`);
more blocks = finer resolution. Because it matches spectral *moments* rather than
individual eigenvalues, interior poles at a fixed `-blocks` can sit at a pole-strength
centroid of a cluster rather than on any one true root.

```sh
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -dip -solver lanczos -blocks 100
```

### `-solver davidson`

Matrix-free **block Davidson–Liu**: root-targets the algebraically lowest `-nroots`
eigenpairs, iterating each to a residual threshold with a diagonal `(θ−D)⁻¹`
preconditioner. When you want a handful of converged interior eigenvalues (e.g. the lowest
~20 core-edge roots) rather than a broad envelope, it hits the exact positions at a
fraction of the Lanczos subspace size — this is what reproduces a legacy `adc4_diag.x`
Davidson run directly. Flags: `-nroots` (roots to converge), `-convthr` (residual 2-norm
threshold, a.u.), `-maxdavsp` (subspace cap before a thick restart), `-maxdavit`
(iteration cap). Works for both `-sip` (including CVS `-order 4`) and `-dip`.

```sh
# lowest 8 O 1s core roots of a CVS-ADC(4) run, converged to 1e-3 a.u.
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -sip -order 4 -core 0 -sym 0 \
    -solver davidson -nroots 8 -convthr 1e-3
```

### `-solver lanczos-lowmem`

The same block-Lanczos band, re-cast to keep only a handful of Krylov panels resident
instead of the whole basis — the memory mode that puts the full DIP band of large systems
within reach of a GPU. `-lowmem-block 0` (the default width) is the faithful theADCcode
short recurrence: block width == the 2h main-space size, a Tarantelli subspace-iteration
gate plus a banded eigensolver, with only ~4 n×main panels live at once. A `-lowmem-block`
*below* `main` selects a device-frugal full-reorthogonalization variant instead (3 blocks on
the GPU, the full basis staged in host RAM) — exact on the states it reaches, but a block
narrower than `main` cannot span every pole-carrying direction.

```sh
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -dip -solver lanczos-lowmem -sym all
```

### Distributed multi-GPU — `-mgpu`

At production scale one whole-band Mode B Krylov block can dwarf a single GPU (≈137 GB for
the production system, past a 141 GB H200). `-mgpu N` **row-partitions one sector across N GPUs**: the
resident state — the live n×main Krylov panels and the block-sparse operator — is split along
the config (row) dimension, so a block that fits nowhere alone fits spread over a node's pool.
Every solver reduction (the α coefficients, the CGS2 projection, the Gram, dots and norms)
contracts the row dimension, so each becomes a device-local partial plus a tiny all-reduce;
only the mat-vec crosses devices, gathering the remote input band per apply — over **NVLink**
(peer-to-peer copy) when the backend supports it, else staged through the host. It scales to
a full 8×H200 NVLink/NVSwitch node.

`-mgpu` requires `-dip -solver lanczos-lowmem -lowmem-block 0` and a fast inter-GPU link.
Sectors run **serially**, each spanning the whole pool — in contrast to `-gpus`, which runs
*independent* sectors concurrently, one GPU each. Row-partitioning divides the operator by the
pool size (≤ 8), so the multi-TB satellite region of a whole-band production run still overflows the
node — pair `-mgpu` with [`-matfree on`](#matrix-free-operator---matfree), which recomputes that
region instead of storing it. Build the CUDA (or HIP) binary, then:

```sh
# row-partition each DIP sector of the production system across all 8 H200 of an NVLink node
adcgo-cuda -fcidump system.fcidump -dip -order 2 \
    -solver lanczos-lowmem -lowmem-block 0 -mgpu 8 \
    -backend cuda -spin both -sym all -blocks 200
```

See [`scripts/helix/HELIX.md`](scripts/helix/HELIX.md) for a complete SLURM job
(`--gres=gpu:H200:8`).

### Matrix-free operator — `-matfree`

By default the block-sparse ADC operator is **materialized**: every nonzero block is assembled
once and kept resident, so each mat-vec is a batched GEMM. For a large sector the dominant
blocks — the DIP 3h1p↔3h1p satellite region, the SIP ADC(4) 2h1p×3h2p / ADC(3) 2h1p² coupling —
are the resident-memory ceiling: hundreds of GB to several TB, larger than a whole 8×H200 node
for the production system. `-matfree on` **recomputes those blocks on the fly from the MO integrals each
mat-vec and never stores them**, collapsing the resident footprint to the Krylov panels plus the
small main/coupling blocks (the direct-σ approach theADCcode uses). `-matfree auto` decides per
block by dense size against `-maxmem`; `off` (default) keeps everything materialized.

It trades recompute per mat-vec for the removed memory ceiling, and runs everywhere the dense
path does: on the host, on a GPU (`-backend cuda`, a custom recompute kernel reading a
device-resident ERI tensor), and composed with `-mgpu` (the partitioned dense blocks and panels
stay on-device while the satellite region is recomputed). This is what puts a **whole-band**
DIP or SIP run of a large system on a single node without dropping polarization or freezing extra
orbitals.

```sh
# whole-band DIP at production scale: matrix-free satellite region, row-partitioned across 8 GPUs
adcgo-cuda -fcidump system.fcidump -dip -order 2 \
    -solver lanczos-lowmem -lowmem-block 0 -mgpu 8 -matfree on \
    -backend cuda -spin both -sym all -blocks 200
```

## Generated ISR matrix elements

> **[`internal/adc/isrgen/README.md`](internal/adc/isrgen/README.md) is the full reference.**

`scripts/codegen/generate_adc.py` uses [adcgen](https://github.com/jonasleitner/adcgen) to derive the
ISR secular-matrix blocks of k-fold ionization ADC and emits them as Go element evaluators:
`isrgen/ip`, `dip`, `tip` and `qip` (k = 1…4, classes kh | (k+1)h1p | (k+2)h2p). Each package
is checked element by element against a numpy evaluation of adcgen's fully expanded
expressions, and at first order against Slater–Condon CI.

These packages are an independent **second source**, not a production operator. They
reproduce every element of sip's hand-transcribed ADC(2,2), A9–A22 included, to 3.6e-15.
They also reproduce `dip` (ISR ADC(2)x) block by block in its spin-adapted basis, to
2.8e-14. And they supply the triple- and quadruple-ionization blocks that have no
hand-written counterpart. The solvers above still run on the hand-ported `sip`/`dip`
matrices.

```sh
python scripts/codegen/generate_adc.py --variant dip --schemes adc2x,ci,strict:2 \
    --outdir internal/adc/isrgen/dip
go test ./internal/adc/isrgen/...
```

## Plotting

> **[`cmd/adcanalysis/README.md`](cmd/adcanalysis/README.md) is the full reference**
> for the analysis and plotting pipeline: every `ADCanalysis` and `plotspec` flag,
> the spectrum JSON schema that joins them, and what each rendering knob actually
> does. The section below is the summary.

`cmd/adcgo` writes JSON; `cmd/plotspec` turns that JSON into a figure. The output format
follows the `-out` extension (`.png` / `.svg` / `.pdf`). By default each channel is
Gaussian-broadened onto a shared grid and drawn as one curve; `-stick` draws bare sticks
instead, `-overlay-broadened` draws the curves on top of those sticks, and `-stick-height F`
scales the sticks (sticks and curves are normalised separately, so `-stick-height 0.6` keeps
the bars under the envelope). Sticks are normalised to the tallest one *in the plotted
window*, so `-xrange` zooms rescale them. The mode is picked with `-mode`:

| `-mode` | Input | Plots |
|---|---|---|
| `spectrum` (default) | a `-spectrum` JSON (`-in`) | one broadened curve per decay channel (DIP) or per orbital (SIP); axis/title switch on `meta.kind` |
| `tdm` | a `-tdm` JSON (`-in`) | the **transition-dipole spectrum** — peaks at each transition energy, height = oscillator strength |
| `ees` | a SIP + a DIP JSON (`-sip`, `-dip`) | electron-emission spectrum σ(ε) = ∫ S_in(E)·S_fin(E−ε)/N(E) dE |
| `panel` | SIP + DIP JSON | 3-panel composite (SIP sticks, DIP sticks, EES) |
| `stack` | several spectrum JSONs (`-stack` / `-stack-manifest`) | **energy-offset waterfall** — one envelope per conformer, baselined at its relative energy |

```sh
# Decay-channel spectrum (Meitner-Auger/ICD/ETMD)
go run ./cmd/plotspec -in spec.json -out spectrum.png -fwhm 1.2

# Transition-dipole spectrum from a -tdm run
go run ./cmd/adcgo -fcidump testdata/h2o.fcidump -sip -order 3 \
    -mo testdata/h2o.mo.json -solver dense -tdm -out tdm.json
go run ./cmd/plotspec -mode tdm -in tdm.json -out tdm.png
go run ./cmd/plotspec -mode tdm -in tdm.json -out tdm_sticks.png -stick -xrange 500-560

# Sticks with the broadened envelope over them, sticks scaled to 70% of the curve
go run ./cmd/plotspec -mode tdm -in tdm.json -out tdm_both.png \
    -stick -overlay-broadened -stick-height 0.7 -fwhm 1.5 -xrange 500-560
```

### `-mode tdm`

Flattens a `-tdm` document into a stick spectrum: the x-position of each line is the
photon energy `omega_ev`, the height is the oscillator strength `osc`, and the three
transition families become the plotted channels — **`emission`** (ion→ion),
**`cross-emission`** (core→valence X-ray, `-order 4`), and **`photoionization`** (per-virtual
Dyson channels). Dipole-forbidden lines (`osc ≤ 0`) are dropped. All the shared rendering
controls apply: `-fwhm`, `-stick`, `-overlay-broadened`, `-stick-height`, `-xrange`,
`-absolute`, `-colorblind`, and the raster `-width` / `-height` / `-dpi`.

Common `plotspec` flags: `-in` / `-out`, `-fwhm F` (broadening FWHM, eV), `-stick`,
`-overlay-broadened` (curves over the sticks), `-stick-height F` (scale the sticks),
`-xrange LO-HI`, `-absolute` (raw instead of tallest-peak = 1), `-exp FILE` (dotted
reference overlay, `spectrum` mode), `-colorblind` (Okabe–Ito palette). Reference spectra
for overlays live in [`testdata/reference/spectra/`](testdata/reference/spectra).

## Flags

`adcgo -h` prints this table tiered: the methods, the ADC orders, the solvers and the
knobs that decide whether a large run fits, one line each. Each line names a topic, and
`adcgo -h <topic>` opens it with the full text of every flag it owns — `adcgo -h order`,
`adcgo -h order 4`, `adcgo -h solver`, `adcgo -h lowmem`, `adcgo -h fano`. `adcgo -h
topics` lists them all; `adcgo -h all` is the unabridged flag dump.

| Flag | Default | Meaning |
|---|---|---|
| `-fcidump PATH` | — | FCIDUMP with MO integrals (required) |
| `-dip` | off | solve DIP-ADC(2) |
| `-sip` | off | solve IP-ADC(n) |
| `-order N` | 3 | SIP order: 2, 3, or 4 (4 = CVS Dyson ADC(4), needs `-core`) |
| `-core LIST` | — | CVS core orbitals for `-order 4`: comma-separated 0-based occupied indices |
| `-sym SEL` | all | target irrep: `all` \| `none` \| 0-based index |
| `-spin SEL` | both | DIP spin sector: `both` \| `singlet` \| `triplet` |
| `-mo PATH` | — | MO/overlap/dipole sidecar (needed by populations, `-spectrum -dip`, `-tdm`) |
| `-solver S` | lanczos | `lanczos` (whole-band) \| `lanczos-lowmem` (memory-frugal band, Mode B) \| `davidson` (root-targeting) \| `dense` (full diagonalization) |
| `-blocks N` | 100 | block-Lanczos iterations; Krylov dim = N × 2h-space size |
| `-lowmem-block N` | 0 | `-solver lanczos-lowmem` block width; 0 = 2h main-space size (faithful short recurrence), `< main` = device-frugal full-reorthogonalization mode |
| `-backend B` | gonum | `gonum` \| `hip` \| `cuda` \| `auto` (build-tag gated) |
| `-gpus N` | 0 | `-backend cuda\|hip`: max GPUs for concurrent per-sector solves (0 = all visible) |
| `-mgpu N` | 0 | `-dip -solver lanczos-lowmem -lowmem-block 0`: row-partition ONE sector across N GPUs (needs NVLink); sectors run serially |
| `-matfree M` | off | recompute the memory-dominant operator blocks each mat-vec instead of storing them: `off` \| `auto` \| `on`. DIP 3h1p↔3h1p satellite region and SIP ADC(4)/ADC(3) coupling; host, GPU (`-backend cuda`), and `-mgpu` |
| `-maxmem GB` | 4 | `-matfree auto` threshold: a block whose dense size exceeds this many GB is applied matrix-free |
| `-ps-thresh P` | 1.0 | drop states with pole strength below P percent |
| `-coeff-thresh C` | 0.1 | drop leading components with \|coeff\| below C |
| `-spectrum` | off | emit a stick spectrum: decay channels (DIP + `-mo`) or per orbital (SIP); DIP without `-mo` falls back to `-bare` |
| `-bare` | off | emit a bare per-state stick spectrum (energy + pole strength, one `states` channel); implies `-spectrum` |
| `-convert FILE` | — | convert an existing `-dip`/`-sip` solver document JSON into its bare spectrum (no re-solve); needs `-dip` or `-sip` |
| `-init-atom A` | O | initial core-ionized site (spectrum) |
| `-holes` | off | hole-resolved spectrum, no initial site assumed: DIP `A^-2`/`A^-1 B^-1`, SIP `A^-1`; needs `-mo`, implies `-spectrum` |
| `-group SPEC` | — | decay-site grouping `NAME=col,~col` (repeatable; bare = interactive) |
| `-min-weight` / `-min-fraction` / `-include-zero` | 0 / 0 / off | channel thresholds (spectrum) |
| `-st-ratio R` | 3.0 | singlet:triplet ratio recorded in spectrum meta |
| `-tdm` (`-rassi`) | off | emit transition dipole moments (needs `-sip -mo`) |
| `-tdm-osc-thresh T` | 1e-6 | drop photoionization channels below oscillator strength T |
| `-out PATH` | stdout | write JSON here |
| `-profile` | off | per-sector solver phase timings to stderr |

## Backends

Default is pure-Go (`gonum`); the accelerated backends are build-tag gated and selected
at runtime with `-backend`. They use cgo, so they also need a C compiler (`gcc`).

| Backend | Needs | Build |
|---|---|---|
| `openblas` (multicore CPU) | OpenBLAS + LAPACKE dev packages (`libopenblas-dev liblapacke-dev` / `openblas-devel lapack-devel`) | `go build -tags openblas -o adcgo ./cmd/adcgo` |
| `hip` (AMD) | ROCm under `/opt/rocm` (hipBLAS, hipSOLVER, `hipcc`, `hipify-perl`); the same `.cu` kernels are translated by HIPIFY and compiled first | `. scripts/gpu/hip_kernels.sh && adcgo_hip_kernels && go build -tags hip -o adcgo ./cmd/adcgo` |
| `cuda` (NVIDIA) | CUDA toolkit with `nvcc`; the `.cu` kernels are compiled first | `scripts/helix/build_adcgo_cuda_helix` → `./adcgo-cuda` |

```sh
./adcgo -fcidump testdata/h2o.fcidump -dip -sym all       # openblas build: no -backend needed
./adcgo -fcidump testdata/h2o.fcidump -dip -backend hip -sym 0 -spin singlet
./adcgo-cuda -fcidump testdata/h2o.fcidump -dip -backend cuda -sym all
```

If the `openblas` link stops on undefined LAPACK symbols from LAPACKE (`dlatms_` and the like), its
LAPACK libraries are outside the linker's search path: add `CGO_LDFLAGS="-Wl,-rpath-link,<their dir>"`.

A HIP kernel loads only on the GPU architecture it was compiled for, as the runtime reports it.
Under `HSA_OVERRIDE_GFX_VERSION` (once needed for GPUs an older ROCm did not know) that is the
overridden architecture: build the kernels for it (`GOHPC_HIP_ARCH`), or leave the override off
where ROCm runs the GPU natively.

`go build -tags cuda` alone does **not** rebuild the `.cu` kernels; it links whatever
kernel objects are on disk, and `-tags hip` likewise. Run the build script after editing a
kernel. The `.cu` files are the only kernel source: the HIP translation (`*.hip.cpp`) is
regenerated by the script and never edited. Cluster specifics
(modules, GPU models, SLURM): [`scripts/helix/HELIX.md`](scripts/helix/HELIX.md).

With `-backend auto` the solver calibrates each available backend once and picks the
predicted-fastest per sector (measuring the real mat-vec cost, not a flop estimate).

On a multi-GPU node there are two independent parallelism axes: `-gpus N` runs *independent*
sectors concurrently (one GPU per DIP spin×irrep or SIP irrep), while `-mgpu N` row-partitions
a *single* sector across N GPUs for a whole-band block too large for one device — see
[Distributed multi-GPU](#distributed-multi-gpu---mgpu).

## Tests

```sh
go test ./...          # full validation (slow gates included)
go test -short ./...   # fast subset
go test -tags hip ./...     # + GPU cross-backend gates (cuda likewise)
```

Validation is layered: MP2 energy reconstruction (M0); DIP cross-checked against
theADCcode's `adcdip*.out` on matched DZP+diffuse integrals (M4); SIP against pyscf's
`ip_adc` on the same integrals (M5); the CVS ADC(4) blocks bit-exact against theADCcode's
B2 tape; and the transition-dipole machinery against hermetic Slater–Condon determinant
oracles. The generated ISR packages (`internal/adc/isrgen`) add an
independent symbolic derivation as a second source for the `sip` and `dip` elements.

## Regenerating fixtures (needs pyscf)

```sh
python scripts/fixtures/gen_fcidump.py       # h2o.fcidump + h2o.mo.json + h2o.ref.json
python scripts/fixtures/gen_ref_fcidump.py   # matched DZP+diffuse integrals for the M4 DIP gate
python scripts/fixtures/gen_sip_ref.py       # pyscf IP-ADC + Dyson reference (M5)
```

The committed ADCgo output fixtures are regenerated with the corresponding `-out` runs;
do **not** regenerate the FCIDUMPs to add a sidecar key (it moves ~110 near-zero
integrals by ~1e-13 and breaks the bit-exact gates — use the scripts' `--sidecar-only`
path instead).
