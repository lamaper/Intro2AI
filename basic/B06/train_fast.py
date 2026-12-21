"""Fast LSTM trainer for B06: trains on stride-sampled windows covering all train text."""
import sys, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import LSTMTextGenerator, EMBED_SIZE, HIDDEN_SIZE

STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 20
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
BS = 64
LR = 1e-3
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

bench = dataset.load_benchmark()
train_text = bench["train_text"]; val_text = bench["val_text"]
c2i = bench["char_to_idx"]; i2c = bench["idx_to_char"]; V = bench["vocab_size"]
L = dataset.DEFAULT_SEQ_LENGTH
print("train_len", len(train_text), "val_len", len(val_text), "vocab", V, flush=True)

class StridedChars(Dataset):
    def __init__(self, text):
        self.data = [c2i[ch] for ch in text]
        self.starts = list(range(0, len(self.data) - L, STRIDE))
    def __len__(self):
        return len(self.starts)
    def __getitem__(self, i):
        s = self.starts[i]
        return torch.tensor(self.data[s:s+L], dtype=torch.long), torch.tensor(self.data[s+1:s+L+1], dtype=torch.long)

train_ds = StridedChars(train_text)
g = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True, generator=g)

class ValDS(Dataset):
    def __init__(self, text):
        self.data = [c2i[ch] for ch in text]
    def __len__(self):
        return max(0, len(self.data) - L)
    def __getitem__(self, i):
        return torch.tensor(self.data[i:i+L], dtype=torch.long), torch.tensor(self.data[i+1:i+L+1], dtype=torch.long)
val_loader = DataLoader(ValDS(val_text), batch_size=256, shuffle=False)

model = LSTMTextGenerator(V, EMBED_SIZE, HIDDEN_SIZE)
crit = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)

@torch.no_grad()
def evaluate():
    model.eval(); correct = tot = 0; ce_sum = 0.0; n = 0
    for x, y in val_loader:
        out = model(x)
        ce_sum += crit(out.reshape(-1, V), y.reshape(-1)).item() * y.numel()
        correct += (out.argmax(-1) == y).sum().item(); tot += y.numel(); n += y.numel()
    return ce_sum / n, 100.0 * correct / tot

t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    model.train(); tot_loss = 0.0; ntok = 0
    for x, y in train_loader:
        opt.zero_grad(); out = model(x); loss = crit(out.reshape(-1, V), y.reshape(-1)); loss.backward(); opt.step()
        tot_loss += loss.item() * y.numel(); ntok += y.numel()
    ce, acc = evaluate()
    print(f"EPOCH {ep}/{EPOCHS} train_ce={tot_loss/ntok:.4f} val_ce={ce:.4f} val_nextchar_acc={acc:.2f}% elapsed={time.perf_counter()-t0:.0f}s", flush=True)

res = HERE / "results"; res.mkdir(exist_ok=True)
torch.save({"model_state_dict": model.state_dict(), "char_to_idx": c2i, "idx_to_char": i2c}, res / "lstm_model.pth")
print("saved", res / "lstm_model.pth")
