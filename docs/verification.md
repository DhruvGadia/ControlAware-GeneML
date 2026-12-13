# Reproducing the software checks

[Overview](../README.md) · [Method notes](methods.md)

## Environment

Tested in an isolated 64-bit Windows environment with CPython 3.12.14, NumPy 2.3.5 and pandas 3.0.1. Install from [the lock file](../requirements-lock.txt) using Python 3.12. The suite uses the standard library's unittest runner and generates all inputs locally.

From the checkout root, run

```bash
python -m pip check
python -B -m unittest discover -s tests -v
python -B -m src.demo
python -B -m src.experiment plan
python -B -m src.experiment synthetic --run example
python -B -m src.experiment synthetic --run example
```

**Observed locally** · The suite passed 100 tests in 28.340 seconds. The first example run wrote 420 checkpoint records. A fresh process verified and reused 420, writing zero new checkpoints. The [CI workflow](../.github/workflows/tests.yml) runs the tests and numerical example on Linux and Windows. Local timing is independent of CI.

The plan command counts 47,580 synthetic policy jobs across a full grid. The example uses a small demonstration schedule. It exercises all six arms on a single assignment with reduced repetitions. No full-grid runtime is claimed. The checks cover small exact enumerations, score ties, synchronized votes, penalty scaling, changes to reserved arrays, group separation, paired metrics, cache equivalence and failure recovery.

## Benchmark

Set these environment variables to one before **both** trials to limit numerical library threads.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
```

In PowerShell use

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
```

Use distinct unused labels for each trial. Run the following commands sequentially in the same environment.

```bash
python -B -m src.benchmark trial_a --no-fit-cache
python -B -m src.benchmark trial_b
python -B -m src.project_cost trial_a trial_b
```

The [benchmark](../src/benchmark.py) constructs 246 artificial rows and 19,040 features with correlated blocks and some rounded values. Seed 934 was used for both trials. It samples three training designs and selected variants, two perturbation pairs, scoring and compressed storage round trips. Disabling the fit cache recomputes reusable training statistics for each policy. Shared numerical kernels, fixed schedules and roster checks are unchanged.

| Observed measurement | No fit cache | Fit cache |
| --- | ---: | ---: |
| Elapsed wall time | 56.464 s | 19.435 s |
| CPU time in measured operations | 50.859 s | 18.203 s |
| Peak process working set | 411.22 MiB | 427.80 MiB |
| Temporary compressed bytes | 1,490,387 | 1,490,387 |

One trial per configuration gives a local timing illustration. OS caching and other processes may affect this difference. Memory covers the entire Python process including generated inputs. CPU time sums the individual timed sections. The [comparison utility](../src/project_cost.py) also extrapolates to a larger schedule. Its projections are planning assumptions only.

**Agreement** · All 276 canonical record hashes matched. These comprise 70 fitting records including infeasibilities, two paired perturbations, 68 calibration records, 68 prediction records and 68 metric records. Two fixed intersections had only three and two candidates respectively for ten positions. Both trials recorded these outcomes explicitly and skipped downstream scoring for them. No accuracy claim follows from this comparison.

## Recovery and boundaries

The runner accepts generated fixtures only. Each stage is sealed before the next begins. The run manifest checks input, schedule, software and environment identity. To resume, repeat the same command from the same environment with the same run ID. Keep any incomplete or corrupt checkpoint for diagnosis. A different implementation or dependency set needs a new run ID.

Synthetic run artifacts remain in `results/runs/synthetic/` and timing logs in `results/benchmarks/`. No generated records, external datasets or model artifacts are needed in a fresh checkout. All timing and count values here concern software verification on artificial inputs.
