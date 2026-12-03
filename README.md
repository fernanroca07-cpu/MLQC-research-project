# How long does a surface code protect a logical qubit?

This project uses Stim and PyMatching to simulate a rotated surface-code memory. It asks two questions. If a qubit must survive six rounds of error detection, how much does increasing the code distance help? At a fixed distance and noise level, how does the failure rate change when the memory runs for two rounds instead of six?

## Increasing code distance at a fixed duration

<img width="522" height="347" alt="Screenshot 2026-12-03 at 2 38 21 PM" src="https://github.com/user-attachments/assets/5b707610-d6d6-4e4b-9139-5b616525c32c" />


Each curve uses **six rounds** of stabilizer measurements, so the three code sizes protect the qubit for the same number of cycles. The Z-basis simulation used 20,000 shots at each of 13 noise settings from 0.1% to 2%. Error bars show one binomial standard error.

| Noise probability per location | Distance 5 failure rate | Distance 7 | Distance 9 |
| --- | ---: | ---: | ---: |
| 1.214% | 15.310% | 14.680% | 14.140% |
| 1.558% | 24.085% | 26.315% | 27.320% |

At 1.214% noise, the largest code had the lowest observed failure rate. At 1.558%, it had the highest. These neighboring samples bracket the crossings for both adjacent distance pairs. The **1.214%–1.558%** range describes this six-round experiment. Estimating an asymptotic threshold would require studying how the crossings change with code size and memory duration. [Six-round data](threshold_fixed_6_rounds/results.csv) · [Run settings](threshold_fixed_6_rounds/settings.json)

## Increasing memory duration at a fixed distance

A second experiment compared two and six rounds at five noise settings. At **0.5% noise and distance 9**, the decoder failed on 12 out of 20,000 shots after two rounds and 99 out of 20,000 after six rounds. The observed failure rate rose from **0.060% to 0.495%**. Both rates measure failure over the whole memory experiment. [Two-round data](rounds_comparison/r2/results.csv) · [Six-round comparison data](rounds_comparison/r6/results.csv)

An earlier sweep used distances 3, 5, and 7 and set the round count equal to each distance. Its curves crossed between 0.574% and 0.737% under that different choice of memory duration. [Earlier sweep](threshold_results/threshold.png) · [Guide to the earlier plot](output/pdf/reading_the_threshold_plot.pdf)

## How a shot is scored

Stim samples a noisy circuit and records which parity checks give unexpected outcomes. PyMatching uses those detection events to predict whether the logical measurement flipped. A shot fails when the prediction disagrees with the simulator. The same physical noise probability is applied separately to depolarization after Clifford gates, data-qubit depolarization before each round, flips after reset, and flips before measurement.

## Run the experiments

From the repository root on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install stim pymatching numpy matplotlib
```

Inspect individual decoder predictions, then run the six-round sweep:

```bash
python surface_code.py --distance 5 --rounds 6 --p 0.005 --seed 42
python threshold_plot.py --distances 5 7 9 --rounds 6 --output runs/fixed-6
```

Run the two duration comparisons with their saved noise grids and seeds:

```bash
python threshold_plot.py --rounds 2 --points 5 --p-min 0.002 --p-max 0.0125 --seed 44 --output runs/r2
python threshold_plot.py --rounds 6 --points 5 --p-min 0.002 --p-max 0.0125 --seed 48 --output runs/r6
```

Each sweep writes a CSV with failure counts and rates, a settings file, a crossing report, and PNG and PDF plots. Use `--basis x` to explore X-basis memory. For smaller examples, run `python stim_intro.py` to see detection events in a Bell pair or `python quantum_error_correction.py` to trace a single bit flip through a three-qubit repetition code.
