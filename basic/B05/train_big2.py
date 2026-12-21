"""B05 v2: train RNNClassifier on a larger synthetic dataset with env-configurable size/epochs."""
import os, sys, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset, student
torch.set_num_threads(int(os.environ.get('NT', '3')))
N_TRAIN = int(os.environ.get('N', '400000'))
N_VAL = 8000
EPOCHS = int(os.environ.get('EPOCHS', '20'))
LR = float(os.environ.get('LR', '1.5e-3'))
BS = int(os.environ.get('BS', '512'))
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
t0 = time.perf_counter()
Xtr, ytr = dataset.make_synthetic(N_TRAIN, seed=123)
Xva, yva = dataset.make_synthetic(N_VAL, seed=999)
print('data', Xtr.shape, Xva.shape, round(time.perf_counter()-t0,1), flush=True)

def tens(X, y):
    return torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).unsqueeze(-1), torch.from_numpy(np.asarray(y, dtype=np.int64))
xtr, ytr_t = tens(Xtr, ytr); xva, yva_t = tens(Xva, yva)
g = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(TensorDataset(xtr, ytr_t), batch_size=BS, shuffle=True, generator=g)
val_loader = DataLoader(TensorDataset(xva, yva_t), batch_size=2048, shuffle=False)

model = student.RNNClassifier()
crit = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

@torch.no_grad()
def evaluate():
    model.eval(); c = t = 0
    for x, y in val_loader:
        c += (model(x).argmax(1) == y).sum().item(); t += y.size(0)
    return 100.0 * c / t

best = -1; best_state = None
for ep in range(1, EPOCHS + 1):
    model.train(); ls = 0.0
    for x, y in train_loader:
        opt.zero_grad(); out = model(x); loss = crit(out, y); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ls += loss.item() * y.size(0)
    sch.step()
    acc = evaluate()
    if acc > best:
        best = acc; best_state = copy.deepcopy(model.state_dict())
        torch.save(best_state, HERE / 'results' / 'rnn_model_big2.pth')
    print(f'EPOCH {ep}/{EPOCHS} loss={ls/len(xtr):.4f} val_acc={acc:.2f}% best={best:.2f}% t={time.perf_counter()-t0:.0f}s', flush=True)
print('DONE best', best, flush=True)
