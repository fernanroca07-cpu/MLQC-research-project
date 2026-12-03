"""Compare rotated surface-code memory decoders and plot logical failure rates."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pymatching
import stim
from surface_code import make_surface_circuit

def standard_error(errors, shots):
    if shots < 1 or not 0 <= errors <= shots:
        raise ValueError("Require shots > 0 and 0 <= errors <= shots")
    rate = errors/shots
    return float(np.sqrt(rate * (1 - rate) / shots))


def plot_results(rows, distances, probabilities, basis, output):
    fig, ax = plt.subplots(figsize=(9,6))
    for d in distances:
        subset = [row for row in rows if row["distance"] == d]
        ax.errorbar(probabilities, [row["rate"] for row in subset],
                    yerr=[row["standard_error"] for row in subset],
                    marker="o", capsize=3, label=f"d={d}, rounds={subset[0]['rounds']}")
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Physical noise probability per configured location")
    ax.set_ylabel("Logical failure probability per complete experiment")
    ax.set_title(f"Rotated surface-code memory ({basis.upper()}) - PyMatching")
    ax.grid(alpha=0.25)
    if probabilities[0] <= 0.01 <= probabilities[-1]:
        ax.axvline(0.01, color="black", linestyle="--", label="1% reference")
    ax.legend()
    fig.text(0.5, 0.015, "±1 standard error. Zero observed failures gives zero estimated standard error.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(output / "threshold.png", dpi=180)
    fig.savefig(output / "threshold.pdf")
    plt.close(fig)


def crossing_report(rows, distances, probabilities):
    lines = ["Adjacent-distance crossing brackets (point estimates only)"]
    rates = {d: np.array([row["rate"] for row in rows if row["distance"] == d])
            for d in distances}
    for a, b in zip(distances, distances[1:]):
        diff = rates[b] - rates[a]
        brackets = [f"[{probabilities[i]:.6g}, {probabilities[i + 1]:.6g}]"
                    for i in range(len(probabilities) - 1) if diff[i] * diff[i + 1] < 0]
        lines.append(f"d={a} vs d={b}: " + (", ".join(brackets) or "No strict sign change."))
    if len(distances) == 1:
        lines.append("Use multiple distances to estimate a crossing.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--distances", nargs="+", type=int, default=[5, 7, 9])
    ap.add_argument("--rounds", type=int, default=6, help="Fixed cycles per shot (default: use each code distance)")
    ap.add_argument("--shots", type=int, default=20000, help="Test shots per plot point")
    ap.add_argument("--points", type=int, default=13)
    ap.add_argument("--p-min", type=float, default=0.001)
    ap.add_argument("--p-max", type=float, default=0.02)
    ap.add_argument("--basis", choices=["x", "z"], default="z")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=Path("threshold_results"))
    args = ap.parse_args()
    if args.rounds is not None and args.rounds < 1:
        ap.error("--rounds must be ast least 1")
    distances = sorted(set(args.distances))
    if (any(d < 3 or d % 2 == 0 for d in distances) or args.shots < 1
            or args.points < 2 or args.seed < 0 or not 0 < args.p_min < args.p_max < 0.5):
        ap.error("Use odd distances >= 3, positive shots, >= 2 points, a nonnegative seed, and 0 < p-min < p-max < 0.5")
    args.output.mkdir(parents=True, exist_ok=True)
    ps = np.geomspace(args.p_min, args.p_max, args.points)
    test_seeds = iter(np.random.SeedSequence(args.seed).spawn(len(distances) * len(ps)))
    metadata = dict(vars(args), output=str(args.output), rounds=args.rounds if args.rounds is not None else "distance",
                    stim_version=stim.__version__, decoder="PyMatching",
                    noise="All four generator noise probabilities equal p",
                    metric="Logical failure probability per full experiment",
                    error_bars="Plus/minus one binomial standard error")
    (args.output / "settings.json").write_text(json.dumps(metadata, indent=2))
    rows = []
    fields = ["distance", "rounds", "p", "shots", "decoder", "errors", "rate", "standard_error"]
    with (args.output / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for d in distances:
            rounds = args.rounds 
            for p in ps:
                circuit = make_surface_circuit(distance=d, rounds=rounds, p=float(p), basis=args.basis)
                model = circuit.detector_error_model(decompose_errors=True)
                decoder = pymatching.Matching.from_detector_error_model(model)
                seed = int(next(test_seeds).generate_state(1, dtype=np.uint64)[0])
                sampler = circuit.compile_detector_sampler(seed=seed)
                errors = 0
                for start in range(0, args.shots, 5000):
                    events, actual = sampler.sample(min(5000, args.shots - start), separate_observables=True)
                    errors += int(np.count_nonzero(decoder.decode_batch(events)[:,0] != actual[:,0]))
                row = dict(distance=d, rounds=rounds, p=float(p), shots=args.shots, decoder="PyMatching", errors=errors, rate=errors/args.shots, standard_error=standard_error(errors, args.shots))
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(f"d={d} rounds={rounds} p={p:.5f}: {errors}/{args.shots} = {row['rate']:.6f}", flush=True)

    plot_results(rows, distances, ps, args.basis, args.output)
    report = crossing_report(rows, distances, ps)
    (args.output / "crossings.txt").write_text(report + "\n")
    print(report)
    print(f"Saved plots, CSV, settings and crossing brackets to {args.output.resolve()}")


if __name__ == "__main__":
    main()
