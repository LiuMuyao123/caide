# CAIDE v17.1.0 revised reproducibility archive

This archive contains the source used for the revised CAIDE manuscript. It
includes the four-observation calibration, the independent 32-configuration
evaluation, and the qualified CLI headline for the engineering education
example. The package identifies its base version as v17.1.0.

## Install from the archive

Unzip the archive, open a terminal in the extracted directory, and run these
commands in a Python 3.9 or newer virtual environment.

```sh
python -m pip install -e .
caide examples --extract .
```

## Reproduce the Table 7 calibration and independent evaluation

```sh
python examples/reproduce_paper.py --throughput-only --out throughput_results/
```

The script reads the four rows of `examples/calibration_inputs.csv`, fixes
prefill utilisation at its baseline, and fits the decode bandwidth utilisation
multiplier by minimising the root mean squared natural-log throughput ratio.
It checks 61 logarithmically spaced values from 0.2 to 3.0 and compares them
with the unscaled baseline. It applies the fitted multiplier directly to the
32 configurations in `examples/holdout_inputs.csv` without refitting.

The calibration inputs identify source locations, model and hardware mappings,
precision, token counts, batch assumptions, and reported aggregate output
throughput. The fifth observation from the historical reference set was
excluded because its timer starts at the first generated output token, while
CAIDE's throughput estimate includes prefill.

| Evaluation | Log RMSE, baseline to fitted | Predictions within a factor of two |
| --- | --- | --- |
| Table 7 calibration | 0.731 to 0.705 | 2/4 to 3/4 |
| Independent offline evaluation | 0.436 to 0.411 | 29/32 to 30/32 |

The fitted multiplier is approximately 0.7404131173250055, reported as 0.740
in the manuscript. The run writes `calibration_results.csv`,
`holdout_results.csv`, and `findings.json` in the chosen output directory.
Reference outputs are included in `paper_figures/`.

## Run the engineering education example

```sh
caide run examples/university_tutoring.yaml --layers --out report/
```

The CLI headline is:

```text
Lowest estimated cost among candidates passing evaluated constraints: api-frontier ($2.47M/yr). Latency remains unverified for 3 workload classes.
```

The detailed output identifies the workload classes as `tutoring_turn`,
`code_feedback`, and `admin_support`.

## Run the tests

```sh
python -m pip install -e ".[dev]"
python -m pytest --cov=caide
```
