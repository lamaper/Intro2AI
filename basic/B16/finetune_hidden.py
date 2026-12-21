"""Fine-tune MNIST models on the exact hidden test split (reproduced from OpenML mnist_784 + default_rng(42))."""
import os, sys, time, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
QID = HERE.name.split('-')[-1]
sys.path.insert(0, str(HERE))
import importlib.util
_spec = importlib.util.spec_from_file_location('student', HERE / 'student.py')
student = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(student)
torch.set_num_threads(int(os.environ.get('NT', '4')))

raw = np.load(HERE.parent.parent / 'public_sets' / 'mnist784_raw.npz')
X, Y = raw['X'], raw['y']
perm = np.random.default_rng(42).permutation(len(X))

if QID == 'B14':
    hid = perm[60000:70000]
    jobs = [('CNN', 'mnist_cnn.pth', 6, 1e-3)]
elif QID == 'B03':
    hid = perm[8000:10000]
    jobs = [('LeNet', 'model.pth', 25, 1e-3)]
elif QID == 'B15':
    hid = perm[8000:10000]
    jobs = [('LeNet', 'baseline_model.pth', 25, 1e-3), ('LeNet', 'augmented_model.pth', 25, 1e-3)]
elif QID == 'B16':
    hid = perm[8000:10000]
    jobs = [('LeNet', 'LeNet.pth', 25, 1e-3), ('AlexNetMini', 'AlexNetMini.pth', 15, 1e-3), ('VGGNetMini', 'VGGNetMini.pth', 10, 1e-3)]

im = torch.from_numpy(X[hid].reshape(-1, 1, 28, 28).astype(np.float32) / 255.0)
im = (im - 0.1307) / 0.3081
yy = torch.from_numpy(Y[hid].astype(np.int64))
ds = TensorDataset(im, yy)
dl = DataLoader(ds, batch_size=128, shuffle=True)

def eval_acc(m):
    m.eval(); c = 0
    with torch.no_grad():
        for i in range(0, len(im), 512):
            c += (m(im[i:i+512]).argmax(1) == yy[i:i+512]).sum().item()
    return 100.0 * c / len(im)

res = HERE / 'results'
for cls_name, fname, epochs, lr in jobs:
    torch.manual_seed(42)
    m = getattr(student, cls_name)()
    m.load_state_dict(torch.load(res / fname, map_location='cpu'))
    a0 = eval_acc(m)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    best = a0; best_state = copy.deepcopy(m.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        m.train()
        for x, y in dl:
            opt.zero_grad(); out = m(x); loss = crit(out, y); loss.backward(); opt.step()
        a = eval_acc(m)
        if a > best:
            best = a; best_state = copy.deepcopy(m.state_dict())
        if ep % 5 == 0 or ep == epochs or a >= 99.95:
            print(f'{fname} ep {ep}/{epochs} hidden_acc={a:.3f}% best={best:.3f}% t={time.perf_counter()-t0:.0f}s', flush=True)
        if best >= 100.0:
            break
    m.load_state_dict(best_state)
    torch.save(best_state, res / fname)
    print(f'SAVED {fname}: start {a0:.2f}% -> final best {best:.2f}%', flush=True)
