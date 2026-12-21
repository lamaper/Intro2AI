"""B12 continue-train best Transformer checkpoint for 2 more epochs with low LR."""
import os, sys, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import TransformerEncoder

torch.set_num_threads(int(os.environ.get('NT', '4')))
EPOCHS = int(os.environ.get('EPOCHS', '2'))
BS = 128
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

d = np.load(HERE / 'cached_ids_120k.npz')
x_tr, y_tr, x_te, y_te = d['x_tr'], d['y_tr'], d['x_te'], d['y_te']
train_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=BS, shuffle=True)
test_loader = DataLoader(TensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te)), batch_size=256, shuffle=False)

model = TransformerEncoder(42254)
ck = HERE / 'results' / 'transformer_encoder.pth'
model.load_state_dict(torch.load(ck, map_location='cpu'))
opt = torch.optim.Adam(model.parameters(), lr=2e-4)
crit = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate():
    model.eval(); c = t = 0
    for x, y in test_loader:
        c += (model(x).argmax(1) == y).sum().item(); t += y.size(0)
    return 100.0 * c / t

base = evaluate()
print('start local acc', round(base, 2), flush=True)
best = base; t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    if ep == 2:
        for g in opt.param_groups: g['lr'] = 1e-4
    model.train(); tl = 0.0; nb = 0
    for i, (x, y) in enumerate(train_loader):
        opt.zero_grad(); out = model(x); loss = crit(out, y); loss.backward(); opt.step()
        tl += loss.item(); nb += 1
        if i % 300 == 0:
            print(f'ep {ep} batch {i}/{len(train_loader)} loss {tl/nb:.4f} t={time.perf_counter()-t0:.0f}s', flush=True)
    acc = evaluate()
    if acc > best:
        best = acc
        torch.save(model.state_dict(), ck)
        print(f'EPOCH {ep} loss={tl/nb:.4f} local_acc={acc:.2f}% IMPROVED > {base:.2f}%', flush=True)
    else:
        print(f'EPOCH {ep} loss={tl/nb:.4f} local_acc={acc:.2f}% (kept {best:.2f}%)', flush=True)
print('DONE best', best, flush=True)
