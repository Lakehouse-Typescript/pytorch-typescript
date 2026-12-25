"""Train in TypeScript and evaluate the saved classifier in Python."""
import subprocess
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from safetensors.torch import save_file, load_file
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

class RowClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(8, 32, batch_first=True)
        self.head = nn.Linear(32, 10)

    def forward(self, x):
        _, hidden = self.gru(x.reshape(-1, 8, 8))
        return self.head(hidden[0])


parser = argparse.ArgumentParser()
parser.add_argument("--gru", action="store_true", help="Read each digit as eight rows")
args = parser.parse_args()
torch.set_num_threads(1)
x, y = load_digits(return_X_y=True)
train_x, test_x, train_y, test_y = train_test_split(
    x / 16, y, test_size=0.2, random_state=42, stratify=y
)
with TemporaryDirectory() as directory:
    folder = Path(directory)
    save_file({
        "trainX": torch.tensor(train_x, dtype=torch.float32),
        "trainY": torch.tensor(train_y, dtype=torch.int32),
        "testX": torch.tensor(test_x, dtype=torch.float32),
    }, folder / "digits.safetensors")
    subprocess.run(["node", "reference/digits.mjs", directory, "--gru" if args.gru else "--dense"],
                   cwd=Path(__file__).resolve().parents[1], check=True)
    model = RowClassifier() if args.gru else nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    model.load_state_dict(load_file(folder / "classifier.safetensors"))
    logits = model(torch.tensor(test_x, dtype=torch.float32))
    saved = load_file(folder / "predictions.safetensors")
    torch.testing.assert_close(logits, saved["logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits.topk(3).indices, saved["top3"].long())
    top3 = (saved["top3"] == torch.tensor(test_y)[:, None]).any(1).sum().item()
    print(f"Held-out top 3: {top3}/{len(test_y)} = {top3 / len(test_y):.2%}")
    correct = (logits.argmax(1) == torch.tensor(test_y)).sum().item()
    print(f"Held-out accuracy: {correct}/{len(test_y)} = {correct / len(test_y):.2%}")
    assert correct / len(test_y) >= .95
