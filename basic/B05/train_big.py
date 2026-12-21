"""Train B05 RNNClassifier on a much larger synthetic dataset (200k train / 4k val)."""
import os, sys, time, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
import student

torch.set_num_threads(int(os.environ.get('NT', '2')))
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

t0 = time.perf_counter()
Xtr, ytr = dataset.make_synthetic(200000, seed=123)
Xva, yva = dataset.make_synthetic(4000, seed=999)
print('data', Xtr.shape, Xva.shape, round(time.perf_counter() - t0, 1), flush=True)

def tensors(X, y):
    x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).unsqueeze(-1)
    yy = torch.from_numpy(np.asarray(y, dtype=np.int64))
    return x, yy

xtr, ytr_t = tensors(Xtr, ytr)
xva, yva_t = tensors(Xva, yva)
g = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(TensorDataset(xtr, ytr_t), batch_size=512, shuffle=True, generator=g)
val_loader = DataLoader(TensorDataset(xva, yva_t), batch_size=1024, shuffle=False)

model = student.RNNClassifier()
crit = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=float(os.environ.get('LR', '2e-3')))
EPOCHS = int(os.environ.get('EPOCHS', '12'))
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

@torch.no_grad()
def evaluate(loader):
    model.eval(); c = t = 0
    for x, y in loader:
        c += (model(x).argmax(1) == y).sum().item(); t += y.size(0)
    return 100.0 * c / t

best = -1; best_state = None
for ep in range(1, EPOCHS + 1):
    model.train(); ls = 0.0
    for x, y in train_loader:
        opt.zero_grad()
        out = model(x)
        loss = crit(out, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ls += loss.item() * y.size(0)
    sch.step()
    acc = evaluate(val_loader)
    if acc > best:
        best = acc; best_state = copy.deepcopy(model.state_dict())
    print(f'EPOCH {ep}/{EPOCHS} loss={ls/len(xtr):.4f} val_acc={acc:.2f}% best={best:.2f}% t={time.perf_counter()-t0:.0f}s', flush=True)

model.load_state_dict(best_state)
res = HERE / 'results'; res.mkdir(exist_ok=True)
torch.save(model.state_dict(), res / os.environ.get('OUTNAME', 'rnn_model.pth'))
print('saved', res / 'rnn_model.pth', 'best', best)
