import torch
from torch import nn

torch.manual_seed(7)

def make_batch(shots, rng, rounds=6, bit_flip_rate=0.06, check_error_rate=0.02):
    # Encode a random 0 or 1 as three copies
    original = torch.randint(2, (shots, ), generator=rng).bool()
    bits = original[:, None].repeat(1, 3)
    history = []

    for _ in range(rounds):
        # physical bit flip persists into later rounds
        flips = torch.rand(shots, 3, generator=rng) < bit_flip_rate
        bits ^= flips

        # Each check is 1 when two neighboring bits disagree
        checks = bits[:, :-1] ^ bits[:, 1:]

        # Measurement error affects only this round's check
        noise = torch.rand(shots, 2, generator=rng) < check_error_rate
        history.append(checks ^ noise)

    majority = bits.sum(dim=1) >= 2
    history = torch.stack(history, dim=1).float()
    return history, majority, original


class GRUDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(
            input_size=2,
            hidden_size=16,
            num_layers=1,
            batch_first=True,
        )
        self.readout = nn.Linear(16, 1)

    def forward(self, history):
        _, final_state = self.gru(history)
        return self.readout(final_state[0]).squeeze(-1)

model = GRUDecoder()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
loss_fn = nn.BCEWithLogitsLoss()
train_rng = torch.Generator().manual_seed(17)

for step in range(1, 1801):
    history, majority, original = make_batch(256, train_rng)
    needs_flip = (majority ^ original).float()

    optimizer.zero_grad()
    loss = loss_fn(model(history), needs_flip)
    loss.backward()
    optimizer.step()

    if step % 300 == 0:
        print(f"Step {step:4d} | training loss {loss.item():.4f}")

# Compare both methods on exactly the same fresh examples
model.eval()
test_rng = torch.Generator().manual_seed(29)
with torch.inference_mode():
    history, majority, original = make_batch(10_000, test_rng)
    predicted_flip = model(history) > 0
    corrected = majority ^ predicted_flip

    baseline_error = (majority != original).float().mean().item()
    gru_error = (corrected != original).float().mean().item()
    print(f"Majority-vote error rate: {baseline_error:.2%}")
    print(f"GRU-assisted error rate: {gru_error:.2%}")
