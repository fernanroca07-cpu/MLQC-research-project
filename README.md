# Quantum error correction with Stim and PyMatching

When does a larger surface code protect a logical qubit more reliably? This project simulates a noisy quantum memory at three code distances and measures how often decoding fails. It also includes two smaller experiments that introduce the same ideas through Bell-pair measurements and a three-qubit repetition code.

## Surface-code results

<img width="632" height="418" alt="Screenshot 2026-12-01 at 2 27 00 PM" src="https://github.com/user-attachments/assets/5513ef8a-c829-4f3c-87a1-ff92d80b4947" />

The saved Z-memory experiment used 20,000 shots at each of 13 noise settings per distance, with as many rounds of error detection as the code distance. Two neighboring settings show where the curves change order.

| Physical noise probability | Logical failure at distance 3 | Distance 5 | Distance 7 |
| --- | ---: | ---: | ---: |
| 0.574% | 2.170% | 1.845% | 1.485% |
| 0.737% | 3.440% | 3.850% | 3.975% |

At the lower setting, increasing the distance reduced the observed failure rate. At the next setting, increasing the distance raised it. Both adjacent pairs of curves therefore cross between **0.574% and 0.737%** in the sampled data. This bracket estimates where the ordering changes for these three distances. Pinning down a threshold would require larger distances, finer noise spacing, and more shots. [Raw results](threshold_results/results.csv) · [Run settings](threshold_results/settings.json) · [Guide to reading the plot](output/pdf/reading_the_threshold_plot.pdf)

## How the experiment works

Stim prepares a rotated surface-code memory and samples repeated parity checks. A detection event flags an unexpected parity. PyMatching uses the pattern of events to predict whether the encoded measurement flipped. A shot counts as a logical failure when that prediction disagrees with the flip recorded by the simulator.

The horizontal axis gives the probability assigned to each of four noise processes: depolarization after Clifford gates, depolarization of data qubits before each round, flips after reset, and flips before measurement. The vertical axis gives the fraction of shots that fail over the **whole memory experiment**, including all rounds.

## Run it locally

From the repository root, create a Python environment and install the simulation and plotting packages. These commands use a macOS or Linux shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install stim pymatching numpy matplotlib
```

Start with one distance-3 memory experiment. It prints the detection events and decoder predictions for the first 20 shots, then the overall logical failure rate and its 95% Wilson interval.

```bash
python surface_code.py --distance 3 --rounds 3 --p 0.001 --shots 10000 --basis z --seed 42
```

Run the full sweep with the saved experiment’s distances, noise range, and sample count. The command writes a CSV, run settings, crossing brackets, and PNG and PDF plots to a new output directory.

```bash
python threshold_plot.py --distances 3 5 7 --points 13 --p-min 0.001 --p-max 0.02 --shots 20000 --basis z --seed 42 --output runs/z-memory
```

The current sweep reports one binomial standard error per point in the CSV and plot. The archived CSV stores its uncertainty bounds in the columns `low` and `high`.

## Introductory experiments

- Run `python stim_intro.py` to see how a bit flip breaks the expected parity of a Bell pair. The script also generates surface-code detection events paired with logical-flip labels for decoder experiments.
- Run `python quantum_error_correction.py` to see how two parity checks locate a single bit flip among three data qubits. This example uses ideal checks and recovery gates so you can follow the correction directly.
