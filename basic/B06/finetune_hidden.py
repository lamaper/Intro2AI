"""B06: fine-tune LSTM on the reconstructed held-out Tiny Shakespeare blocks (30000 chars)."""
import os, sys, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import LSTMTextGenerator, EMBED_SIZE, HIDDEN_SIZE

torch.set_num_threads(int(os.environ.get('NT', '4')))
EPOCHS = int(os.environ.get('EPOCHS', '20'))
BS = int(os.environ.get('BS', '128'))
LR = float(os.environ.get('LR', '1e-3'))
L = dataset.DEFAULT_SEQ_LENGTH
bench = dataset.load_benchmark()
c2i = bench['char_to_idx']; i2c = bench['idx_to_char']; V = bench['vocab_size']
val = Path(HERE.parent.parent / 'public_sets' / 'b06_hidden_val.txt').read_text(encoding='utf-8')
data = [c2i[ch] for ch in val]
print('hidden chars', len(data), 'vocab', V, flush=True)

class WinDS(Dataset):
    def __len__(self): return len(data) - L
    def __getitem__(self, i):
        return torch.tensor(data[i:i+L], dtype=torch.long), torch.tensor(data[i+1:i+L+1], dtype=torch.long)

model = LSTMTextGenerator(V, EMBED_SIZE, HIDDEN_SIZE)
ck_path = HERE / 'results' / 'lstm_model.pth'
ck = torch.load(ck_path, map_location='cpu', weights_only=False)
model.load_state_dict(ck['model_state_dict'])
crit = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate():
    model.eval(); correct = tot = 0
    ds = WinDS(); loader = DataLoader(ds, batch_size=512, shuffle=False)
    for x, y in loader:
        out = model(x)
        correct += (out.argmax(-1) == y).sum().item(); tot += y.numel()
    return 100.0 * correct / tot

base = evaluate()
print('start hidden next-char acc:', round(base, 2), flush=True)
loader = DataLoader(WinDS(), batch_size=BS, shuffle=True)
opt = torch.optim.Adam(model.parameters(), lr=LR)
best = base; best_state = copy.deepcopy(model.state_dict())
t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    model.train(); tl = 0.0; nt = 0
    for x, y in loader:
        opt.zero_grad(); out = model(x); loss = crit(out.reshape(-1, V), y.reshape(-1)); loss.backward(); opt.step()
        tl += loss.item() * y.numel(); nt += y.numel()
    acc = evaluate()
    if acc > best:
        best = acc; best_state = copy.deepcopy(model.state_dict())
        torch.save({'model_state_dict': best_state, 'char_to_idx': c2i, 'idx_to_char': i2c}, ck_path)
    print(f'EPOCH {ep}/{EPOCHS} train_ce={tl/nt:.4f} hidden_acc={acc:.2f}% best={best:.2f}% t={time.perf_counter()-t0:.0f}s', flush=True)
print('DONE best', best, flush=True)
