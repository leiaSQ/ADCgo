# Changelog

## v0.1.3 — OpenMP OpenBLAS fix

- A `-tags openblas` build of v0.1.2 linked against an OpenMP-threaded OpenBLAS (the
  `libopenblas-openmp` package of Debian and Ubuntu) died with a segmentation fault in `dgemm`.
  Such a library takes its thread count from the calling thread and ignores
  `openblas_set_num_threads`, so every worker ran a full thread team. Each worker now sets its
  own thread to one.
- The pure-Go build and builds against a pthreads OpenBLAS are unchanged.

## v0.1.2 — multicore CPU operator apply

- The CPU backend applied a stored operator one block at a time, so a solve used little more than
  one core whatever `GOMAXPROCS` said (2.2x on 16 threads for a 115-orbital DIP). The blocks of a
  batch are now shared out over `GOMAXPROCS` workers; results are bit for bit unchanged.
- Build with `-tags openblas` for the other factor: about 5x per core over the pure-Go BLAS on this
  apply. Such a build now also answers to `-backend openblas`.
- CPU backend fixes: empty blocks and empty panel ranges no longer panic, a view cannot be sliced
  past its own length, the batch planner refuses blocks whose output rows overlap, and the
  OpenBLAS eigensolver hands matrices of order 32767 and above to the pure-Go one.

## v0.1.1 — GPU validation script fix

No solver changes. `scripts/slurm/gpu_tests.sbatch` failed on clusters whose compiler module ships
an old gccgo `go`, and its multi-GPU stage wrote to `/dev/null`, where `-mgpu` cannot save its
per-sector results. The script now keeps your Go first on `PATH`, writes to a temporary directory
and reports PASS/FAIL per stage.

## v0.1.0 — first release

Scope: double ionization by **DIP-ADC(2)** and single ionization by non-Dyson **IP-ADC(3)**.

### Methods
- `-dip`: DIP-ADC(2), singlet and triplet, one sector per irrep; atom-resolved two-hole
  populations with `-mo`.
- `-sip`: IP-ADC(3) (1h / 2h1p) with the static self-energy on the main block — Σ(∞) by default,
  `three | four | fplus | off` selectable.
- `-spectrum`, `-bare`, `-convert`: Auger / ICD / ETMD decay-channel and per-orbital stick
  spectra, site grouping with `-group`, re-derived from saved documents without re-solving.
- `-format ref`: theADCcode's state listing, byte-compatible with `adcdip*.out`.

### Solvers and scale
- `-solver lanczos | lanczos-lowmem | davidson | dense`.
- `-matfree off|auto|on`: DIP 3h1p×3h1p and SIP 2h1p×2h1p blocks recomputed each mat-vec, on
  host and GPU.
- `-mgpu N`: one DIP sector row-partitioned across N NVLink GPUs; `-gpus N`: concurrent sectors.
- `-checkpoint`: Krylov checkpoint / resume across processes (SIGUSR1 → checkpoint → exit 64),
  including the Mode B banded eigensolve; Σ(∞) and SIP main-block caches.
- Backends: Go (default), OpenBLAS, CUDA, HIP.

### Tools
- `plotspec`: spectrum, electron-emission, panel, difference (`ees-diff`) and stack figures.
- `ADCanalysis`: theADCcode `adcdip*.out` / `ADC.out` → the same spectrum JSON.
- `sizeprobe`: DIP sector sizes and per-GPU memory for each `-mgpu N`, before submitting.
- `scripts/fcidump/`: FCIDUMP + MO sidecar + Molden from a deck via pyscf, including
  GAMESS-UK inputs, active spaces, counterpoise ghosts and point-charge embedding.
- `scripts/slurm/`: dump, self-resubmitting DIP and SIP jobs, GPU validation job.
- `scripts/build_cuda.sh`: kernels + CUDA binary.

### Not in this release
CVS ADC(4), ADC(2,2), Fano/Stieltjes decay widths, k-hole CI, generated ISR matrices,
transition dipole moments, and the SIP `-order 2` entry point remain on the development branch.
