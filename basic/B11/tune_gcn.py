"""CV-tune B11 GCN hyperparameters using the 1624 labeled nodes (stratified 5-fold)."""
import os, sys, time, json, itertools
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
print('labeled', len(labeled), flush=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
folds = [(tr, va) for tr, va in skf.split(labeled, y_np[labeled])]
folds = [(labeled[tr], labeled[va]) for tr, va in folds]

EVAL_EPS = list(range(50, 301, 25))


def run_fold(tr, va, lr, wd, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = student.GCN(x.shape[1], 16, 7)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tr_t = torch.from_numpy(tr)
    va_t = torch.from_numpy(va)
    best_acc, best_ep, last_acc = 0.0, 0, 0.0
    for ep in range(1, 301):
        model.train()
        opt.zero_grad()
        out = model(x, adj)
        loss = F.cross_entropy(out[tr_t], y[tr_t])
        loss.backward()
        opt.step()
        if ep in EVAL_EPS or ep == 300:
            model.eval()
            with torch.no_grad():
                pred = model(x, adj).argmax(1)
                acc = (pred[va_t] == y[va_t]).float().mean().item()
            last_acc = acc
            if acc > best_acc:
                best_acc, best_ep = acc, ep
    return best_acc, best_ep, last_acc


def main():
    grid = []
    for lr in [0.005, 0.01, 0.02]:
        for wd in [2e-4, 5e-4, 1e-3, 2e-3]:
            grid.append((lr, wd))
    results = []
    t0 = time.perf_counter()
    for lr, wd in grid:
        accs, eps = [], []
        for tr, va in folds:
            a, ep, _ = run_fold(tr, va, lr, wd)
            accs.append(a)
            eps.append(ep)
        m = float(np.mean(accs))
        results.append({'lr': lr, 'wd': wd, 'cv': m, 'accs': accs, 'best_eps': eps})
        print(f'lr={lr} wd={wd} cv={m:.4f} eps={eps} t={time.perf_counter()-t0:.0f}s', flush=True)

    results.sort(key=lambda r: -r['cv'])
    print('TOP:', json.dumps(results[:5], ensure_ascii=False), flush=True)
    best = results[0]
    lr, wd = best['lr'], best['wd']
    ep = int(round(float(np.median(best['best_eps']))))
    print('FINAL CONFIG', lr, wd, 'epochs', ep, flush=True)

    # retrain on all labeled nodes with a couple of seeds; pick the one with best train-side stability?
    # Use the seed whose fold-CV best epoch matches, default 42.
    for seed in [42]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = student.GCN(x.shape[1], 16, 7)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        tr_t = torch.from_numpy(labeled)
        for e in range(1, ep + 1):
            model.train()
            opt.zero_grad()
            out = model(x, adj)
            loss = F.cross_entropy(out[tr_t], y[tr_t])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(x, adj).argmax(1)
            tr_acc = (pred[tr_t] == y[tr_t]).float().mean().item()
        res = HERE / 'results'
        res.mkdir(exist_ok=True)
        torch.save(model.state_dict(), res / 'gcn_model.pth')
        print('saved gcn_model.pth train_acc', round(tr_acc, 4), 'seed', seed, flush=True)
        (HERE / 'tune_result.json').write_text(json.dumps({'best': best, 'top5': results[:5], 'final_lr': lr, 'final_wd': wd, 'final_epochs': ep, 'train_acc': tr_acc}, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
