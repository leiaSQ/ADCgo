# Mixed-precision Davidson — branch `mixed-precision`

Experimental. Off unless `ADCGO_QUANT` names `inner=`.

## What it is

- Block Davidson in which a reduced-precision matrix-vector unit (an 8-bit analog or
  photonic processor) does most of the operator applies and float64 still decides the answer.
- float64: basis images `W = M·B`, Rayleigh–Ritz, residuals, the convergence test.
- Reduced precision: the correction equations `(I−uuᵀ)(M−θ)(I−uuᵀ) t = −r`, solved by
  batched preconditioned MINRES (`internal/adc/lanczos/mixedprec.go`).
- A unit error changes a search direction, never a result: a converged root meets
  `-convthr` in float64. A correction that fails to shrink the residual falls back to
  the Davidson–Liu step.
- Davidson only. A Lanczos basis is made of the applies themselves, so the Lanczos
  solvers refuse an `inner=` spec.

## Run it

```sh
# correction solves on the bfloat16 software unit of goHPC's photonic package
ADCGO_QUANT=unit=backend,inner=10 ./adcgo -fcidump testdata/h2o.fcidump -dip -sym 0 \
    -spin singlet -solver davidson -nroots 8 -backend bfloat16 -profile

# the same solves on the converter model: 8 bits, 0.3% read-out noise, host backend
ADCGO_QUANT=bits=8,noise=3e-3,inner=10,diag=host ./adcgo -fcidump testdata/h2o.fcidump \
    -dip -sym 0 -spin singlet -solver davidson -nroots 8 -profile
```

| Key | Meaning |
|---|---|
| `inner=N` | MINRES steps per correction solve, 1..1000; selects this solver |
| `unit=model` (default) | the unit is the converter model below, applied to the whole operator apply |
| `unit=backend` | the unit is the backend's own (`-backend bfloat16`, or `qant` in a `-tags qant` build); `bits=` optional |
| `bits=N` | model bit depth, 2..52 |
| `noise=x` | model read-out noise, relative to full scale |
| `diag=host` | model only: the diagonal part of the apply stays float64 |
| `stage`, `scale`, `seed` | model details, see `quantize.go` |

`-profile` adds two lines per sector:

```
profile <sector> davidson outer=4 float64-columns=45 | unit columns=298 calls=30 solves=30 fallback=3 time=0.05s
profile <sector> unit bfloat16 software unit: block products=21030 elements read=1280506 time in unit=0.01s (summed over threads)
```

`float64-columns` is the figure of merit: operator columns that still need float64.

## Measured

Pyridine DZP, DIP-ADC(2) singlet, 112,120 configurations, 30 roots to `-convthr 1e-5`.
Every row converges to the float64 roots (largest difference 3e-6 meV).

| Correction solves | float64 columns | outer iterations |
|---|---:|---:|
| none (plain Davidson) | 680 | 24 |
| float64, `inner=10` | 261 | 11 |
| bfloat16 unit, `inner=5` / `10` / `20` | 312 / 262 / 251 | 13 / 10 / 10 |
| model 12 bits | 320 | 12 |
| model 8 bits, `diag=host` | 294 | 10 |
| model 8 bits + noise 3e-3, `diag=host` | 385 | 14 |
| model 6 bits, `diag=host` | 385 | 15 |
| model 8 bits + noise 1e-2, `diag=host` | 582 | 23 |
| model 8 bits, diagonal on the unit | 746 | 29 |
| model 4 bits + noise 3e-2, `diag=host` | 684 | 24 |

- The bfloat16 format alone costs nothing: 262 against 261 with exact solves.
- Read-out noise near 1e-2 of full scale is where the gain ends.
- For comparison, a unit doing every apply needs about 12 bits: at 8 bits the Davidson
  roots shift by 1–2 eV.

## Limits

- Wall time on a CPU is longer (447 s against 108 s): the software unit is the same CPU.
  The speed case needs hardware.
- One operator apply is about 239,000 small block products (~150 rows each) on this
  system. A real device pays its per-call overhead on each; the blocks are not packed
  into large weight matrices.
- Memory roughly doubles (60 GB against 29 GB): the unit holds a bfloat16 image of every
  block in both orientations.
- `diag=host` exists for the model only; a backend unit takes the whole apply.
- One backend per sector: no `-mgpu`, and the GPU backends have no unit.
- The `qant` unit (Q.ANT native computing toolkit, `go build -tags qant`) has run against
  the toolkit's CPU backend only: goHPC's tests pass, and the water example above gives
  the same counts as the bfloat16 unit and the float64 roots to 5e-8 Ha. It has not been
  run on photonic hardware.
- Tested on DIP-ADC(2); `go test ./internal/adc/lanczos/ -run MixedPrecision`.
