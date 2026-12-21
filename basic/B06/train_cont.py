"""B06 continue-train from val-best checkpoint with lower LR + denser stride; keep only if val improves."""
import os, sys, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import LSTMTextGenerator, EMBED_SIZE, HIDDEN_SIZE

torch.set_num_threads(int(os.environ.get('NT', '2')))
STRIDE = int(os.environ.get('STRIDE', '6'))
EPOCHS = int(os.environ.get('EPOCHS', '10'))
LR = float(os.environ.get('LR', '3e-4'))
BS = int(os.environ.get('BS', '128'))
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

bench = dataset.load_benchmark()
train_text = bench['train_text']; val_text = bench['val_text']
c2i = bench['char_to_idx']; i2c = bench['idx_to_char']; V = bench['vocab_size']
L = dataset.DEFAULT_SEQ_LENGTH

class StridedChars(Dataset):
    def __init__(self, text):
        self.data = [c2i[ch] for ch in text]
        self.starts = list(range(0, len(self.data) - L, STRIDE))
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        s = self.starts[i]
        return torch.tensor(self.data[s:s+L], dtype=torch.long), torch.tensor(self.data[s+1:s+L+1], dtype=torch.long)

class ValDS(Dataset):
    def __init__(self, text):
        self.data = [c2i[ch] for ch in text]
    def __len__(self): return max(0, len(self.data) - L)
    def __getitem__(self, i):
        return torch.tensor(self.data[i:i+L], dtype=torch.long), torch.tensor(self.data[i+1:i+L+1], dtype=torch.long)

g = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(StridedChars(train_text), batch_size=BS, shuffle=True, generator=g)
val_loader = DataLoader(ValDS(val_text), batch_size=256, shuffle=False)

model = LSTMTextGenerator(V, EMBED_SIZE, HIDDEN_SIZE)
ckpt_path = HERE / 'results' / 'lstm_model.pth'
ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
model.load_state_dict(ck['model_state_dict'])
crit = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

@torch.no_grad()
def evaluate():
    model.eval(); correct = tot = 0; ce = 0.0
    for x, y in val_loader:
        out = model(x)
        ce += crit(out.reshape(-1, V), y.reshape(-1)).item() * y.numel()
        correct += (out.argmax(-1) == y).sum().item(); tot += y.numel()
    return ce / tot, 100.0 * correct / tot

ce0, acc0 = evaluate()
best = acc0; best_state = copy.deepcopy(model.state_dict())
print(f'start val_ce={ce0:.4f} val_acc={acc0:.2f}%', flush=True)
t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    model.train(); tl = 0.0; nt = 0
    for x, y in train_loader:
        opt.zero_grad(); out = model(x); loss = crit(out.reshape(-1, V), y.reshape(-1)); loss.backward(); opt.step()
        tl += loss.item() * y.numel(); nt += y.numel()
    sch.step()
    ce, acc = evaluate()
    if acc > best:
        best = acc; best_state = copy.deepcopy(model.state_dict())
        torch.save({'model_state_dict': best_state, 'char_to_idx': c2i, 'idx_to_char': i2c}, ckpt_path)
    print(f'EPOCH {ep}/{EPOCHS} train_ce={tl/nt:.4f} val_ce={ce:.4f} val_acc={acc:.2f}% best={best:.2f}% t={time.perf_counter()-t0:.0f}s', flush=True)
print('FINAL best', best, flush=True)
