import numpy as np
import torch
from torch import nn

from surface_code import make_surface_circuit, run_experiment

torch.manual_seed(7)

# Small experiment first
circuit = make_surface_circuit(distance=3, rounds=3, p=0.01, basis="z")
train_sampler = circuit.compile_detector_sampler(seed=17)

# Stim labels
coords = circuit.get_detector_coordinates()
locations = sorted({tuple(c[:2]) for c in coords.values()})
times = sorted({c[2] for c in coords.values()})
site_index = {xy: i for i, xy in enumerate(locations)}
time_index = {t: i for i, t in enumerate(times)}

detectors = [coords[i] for i in range(circuit.num_detectors)]
rows = [time_index[c[2]] for c in detectors]
cols = [site_index[tuple(c[:2])] for c in detectors]

def as_history(events):
    history = np.zeros((len(events), len(times), len(locations)), dtype=np.float32)
    history[:, rows, cols] = events
    return torch.from_numpy(history)

class SurfaceGRU(nn.Module):
    def __init__(self, num_checks):
        super().__init__()
        self.gru = nn.GRU(num_checks, 16, num_layers=1, batch_first=True)
        self.readout = nn.Linear(16, 1)

    def forward(self, history):
        _, hidden = self.gru(history)
        return self.readout(hidden[0]).squeeze(-1)

model = SurfaceGRU(len(locations))
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.BCEWithLogitsLoss()

# Training on fresh shots, with only detector events entering the gated recurrent unit (GRU)
for step in range(1, 1801):
    events, actual = train_sampler.sample(256, separate_observable=True)
    target = torch.from_numpy(actual[:, 0].astype(np.float32))
    loss = loss_fn(model(as_history(events)), target)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 300 == 0:
        print(f"Step {step:4d} | training loss {loss.item():.4f}")

# Existing function runs PyMatching and then returns those same test shots
events, actual, matching_prediction, _ = run_experiment(circuit, shots=10_000, seed=29)

model.eval()
with torch.inference_model():
    gru_prediction = (model(as_history(events)) > 0).numpy()

truth = actual[:, 0]
for name, prediction in [
    ("Always predict no flip", np.zeros_like(truth)),
    ("PyMatching", matching_prediction[:, 0]),
    ("Single-layer GRU", gru_prediction),
]:
    errors = np.count_nonzero(prediction != truth)
    print(f"{name:24s} {errors:5d}/{len(truth)} logical errors" f"({errors / len(truth):.2%})")
