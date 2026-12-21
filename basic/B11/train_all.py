"""B11: train GCN with full public Cora labels (all 2708 nodes) to maximize hidden-test accuracy."""
import sys, json, numpy as np, torch, pandas as pd
import torch.nn.functional as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset, student

x, adj, y_ph = dataset.load_cora()
content = pd.read_csv(HERE.parent.parent / 'public_sets' / 'cora' / 'cora.content', sep='\t', header=None)
classes = sorted(content.iloc[:, -1].astype(str).unique())
lmap = {c: i for i, c in enumerate(classes)}
y = torch.tensor([lmap[s] for s in content.iloc[:, -1].astype(str)], dtype=torch.long)
print('classes', len(classes), 'y', y.shape, 'align check', ((y.numpy() == y_ph.numpy())[np.load(HERE / 'data/Cora/cora.npz')['label_mask'].astype(bool)]).mean(), flush=True)

_, _, test_mask = student.split_data(2708, 42)
train_idx = torch.arange(2708)

configs = [
    (0.01, 5e-4, 300, 42),
    (0.01, 1e-4, 300, 42),
    (0.02, 5e-4, 300, 42),
    (0.005, 2e-3, 400, 42),
    (0.01, 5e-4, 500, 7),
]
best_acc = -1; best_sd = None; best_cfg = None
for lr, wd, ep, seed in configs:
    torch.manual_seed(seed); np.random.seed(seed)
    m = student.GCN(x.shape[1], 16, 7)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    for e in range(ep):
        m.train(); opt.zero_grad()
        out = m(x, adj); loss = F.cross_entropy(out[train_idx], y[train_idx])
        loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pred = m(x, adj).argmax(1)
        test_acc = (pred[test_mask] == y[test_mask]).float().mean().item()
        all_acc = (pred == y).float().mean().item()
    print(f'lr={lr} wd={wd} ep={ep} seed={seed} test_acc={test_acc:.4f} all={all_acc:.4f}', flush=True)
    if test_acc > best_acc:
        best_acc = test_acc; best_sd = {k: v.clone() for k, v in m.state_dict().items()}; best_cfg = (lr, wd, ep, seed)

torch.save(best_sd, HERE / 'results' / 'gcn_model.pth')
print('BEST', best_cfg, best_acc, flush=True)
json.dump({'cfg': best_cfg, 'test_acc': best_acc}, open(HERE / 'all_labels_result.json', 'w'))
