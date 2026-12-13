<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/helix-still.svg">
  <img alt="ControlAware-GeneML · Two control groups. One shared threshold." src="assets/helix.svg" width="100%">
</picture>

[![License: MIT](https://img.shields.io/badge/License-MIT-0d9488.svg)](LICENSE)


**ControlAware-GeneML** is a Python framework for studying how the choice of control tissue affects gene selection. It asks whether the same features can distinguish a target group from two reference groups when both must use the same decision threshold.

**Research status** · Synthetic demonstrations and software verification only. Biological and clinical validation have not been performed.

**[Read the complete project guide](docs/ControlAware-GeneML_Project_Guide.pdf)** · PDF · 16 pages

[Methods](docs/methods.md) · [Benchmark](docs/verification.md) · [Test workflow](.github/workflows/tests.yml) · [Citation](CITATION.cff)

## Try it in one minute

Use Python 3.12 and a CPU. The examples generate their own inputs.

```bash
git clone https://github.com/DhruvGadia/ControlAware-GeneML.git
cd ControlAware-GeneML
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m src.demo
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.

The [demo](src/demo.py) uses a single invented feature. At each candidate cutoff, specificity is the fraction of controls strictly below it.

| Cutoff | Control H | Control A | Lower specificity |
| ---: | ---: | ---: | --- |
| 1 | 0.50 | 0.00 | A |
| 3 | 0.50 | 1.00 | H |

The harder group switches. **M2 scores 0.25** by averaging the smaller value in each row. **Reversed averaging scores 0.50** by averaging each column first. These are feature scores in a worked example. They do not measure classifier accuracy.

## How M2 ranks a feature

For one feature direction, let $H_i$ and $A_i$ be the control specificities at the same ordered target value. The weight $w_i$ is the probability that rank $i$ supplies the cutoff in a random subset of training targets.

$$
S_{\mathrm{M2}}=\sum_i w_i\min(H_i,A_i)
\qquad
S_{\mathrm{rev}}=\min\left(\sum_i w_iH_i,\sum_i w_iA_i\right)
$$

Both rules score both directions and retain the better one. M2 gives a lower score when the worse group switches across supported cutoffs in a fixed direction. The comparison tests whether this changes **which features enter the panel**. [Exact weights and tie handling](docs/methods.md) · [NumPy implementation](src/m2.py)

## From training rows to decisions

![Parallel feature selectors feed a common weighted ridge classifier. Separate rows calibrate a shared cutoff before paired evaluation.](assets/pipeline.svg)

The main comparison keeps the training rows, eligible features, panel size and classifier fixed. **M1** counts how often a feature enters both signed shortlists together. Other [baselines](src/selectors.py) cover pooled effects, minimum source AUC, threshold weighting, stability and random panels. [Weighted ridge and elastic-net entry](src/learner.py) provide multivariate controls.

```bash
python -B -m unittest discover -s tests -v
python -B -m src.experiment synthetic --run example
```

Repeat the last command to verify and resume the same run. Artifacts stay under `results/` and are excluded from Git.

## Software verification

**100 tests passed** in the isolated Windows source checkout. A second process verified and reused all **420 checkpoints** without writing new ones.

| Synthetic benchmark · 246 rows × 19,040 features | Elapsed | Timed CPU | Peak memory |
| --- | ---: | ---: | ---: |
| Without fit-local reuse | 56.46 s | 50.86 s | 411.22 MiB |
| With fit-local reuse | 19.43 s | 18.20 s | 427.80 MiB |

All **276 numerical records** matched across these two runs. Each timing is one local observation. [Reproduce the benchmark and inspect its scope](docs/verification.md).

## Repository map

| Component | Purpose |
| --- | --- |
| [M2](src/m2.py) · [Exact arithmetic](src/m2_math.py) · [Selectors](src/selectors.py) | NumPy scoring, ranking and baselines |
| [Fixtures](src/fixtures.py) · [Schedules](src/schedules.py) · [Preprocessing](src/preprocess.py) | Generated pandas tables and group-aware splits |
| [Pipeline](src/pipeline.py) · [Runner](src/experiment.py) · [Checkpoints](src/checkpoints.py) | Fitting, calibration, evaluation and recovery |
| [Metrics](src/metrics.py) · [Explanations](src/explanations.py) | Paired comparisons, stability and coefficient contributions |
| [Tests](tests/) · [Benchmarks](src/benchmark.py) | Python unittest and synthetic resource measurements |

## Scientific limits

The motivating application is colorectal tissue classification. All examples use generated arrays. The public runner accepts no external datasets. Its tests establish numerical behavior on fixtures. They cannot establish a useful biomarker, superiority over another method, biological causation or clinical safety.

No human-derived datasets, trained models or patient-level outputs are distributed.

## License

The published software and associated documentation are licensed under the [MIT License](LICENSE). This license does not grant rights to external datasets, third-party materials or private research records.
