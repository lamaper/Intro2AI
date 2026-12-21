"""B11 tune v2: evaluate fixed-epoch CV curves for top configs; retrain final on all labeled nodes."""
import os, sys, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
import student

torch.set_num_threads(int(os.environ.get('NT', '2')))
x, adj, y = dataset.load_cora()
mask = torch.from_numpy(np.load(HERE / 'data' / 'Cora' / 'cora.npz')['label_mask'])
labeled = np.where(mask.numpy())[0]
y_np = y.numpy()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
folds = [(labeled[tr], labeled[va]) for tr, va in skf.split(labeled, y_np[labeled])]
EVAL = [50, 75, 100, 125, 150, 200, 250]
CONFIGS = [(0.005, 1e-3), (0.005, 2e-3), (0.005, 3e-3), (0.003, 2e-3), (0.007, 2e-3)]


def run_fold(tr, va, lr, wd, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    model = student.GCN(x.shape[1], 16, 7)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tr_t = torch.from_numpy(tr); va_t = torch.from_numpy(va)
    accs = {}
    for ep in range(1, 251):
        model.train(); opt.zero_grad()
        out = model(x, adj); loss = F.cross_entropy(out[tr_t], y[tr_t]); loss.backward(); opt.step()
        if ep in EVAL:
            model.eval()
            with torch.no_grad():
                pred = model(x, adj).argmax(1)
                accs[ep] = (pred[va_t] == y[va_t]).float().mean().item()
    return accs


curves = {}
t0 = time.perf_counter()
for lr, wd in CONFIGS:
    per_ep = {e: [] for e in EVAL}
    for tr, va in folds:
        a = run_fold(tr, va, lr, wd)
        for e in EVAL: per_ep[e].append(a[e])
    curves[f'{lr},{wd}'] = {e: float(np.mean(v)) for e, v in per_ep.items()}
    best_e = max(per_ep, key=lambda e: np.mean(per_ep[e]))
    print(f'lr={lr} wd={wd} ' + ' '.join(f'{e}:{np.mean(per_ep[e]):.4f}' for e in EVAL) + f' | best {best_e}', flush=True)

# pick global best (lr,wd,epoch)
best = max(((lr, wd, e, curves[f'{lr},{wd}'][e]) for lr, wd in CONFIGS for e in EVAL), key=lambda z: z[3])
print('BEST', best, 't', round(time.perf_counter() - t0, 0), flush=True)
lr, wd, ep, cv = best
torch.manual_seed(42); np.random.seed(42)
model = student.GCN(x.shape[1], 16, 7)
opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
tr_t = torch.from_numpy(labeled)
for e in range(1, ep + 1):
    model.train(); opt.zero_grad()
    out = model(x, adj); loss = F.cross_entropy(out[tr_t], y[tr_t]); loss.backward(); opt.step()
model.eval()
with torch.no_grad():
    pred = model(x, adj).argmax(1)
    tr_acc = (pred[tr_t] == y[tr_t]).float().mean().item()
torch.save(model.state_dict(), HERE / 'results' / 'gcn_model.pth')
json.dump({'best': [lr, wd, ep, cv], 'curves': curves, 'train_acc': tr_acc}, open(HERE / 'tune2_result.json', 'w'), ensure_ascii=False, indent=1)
print('FINAL', lr, wd, ep, 'train_acc', round(tr_acc, 4), flush=True)
