"""B08 longer training script (same architectures/data; custom epochs & GP weight)."""
import os, sys, time, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
import student

torch.set_num_threads(int(os.environ.get('NT', '4')))
EPOCHS = int(os.environ.get('EPOCHS', '80'))
N_SAMPLES = int(os.environ.get('N', '12000'))
GPW = float(os.environ.get('GPW', '1.0'))
SEED = 42
METHODS = ['Vanilla', 'Label Smoothing', 'Gradient Penalty']

train = dataset.load_benchmark(N_SAMPLES, SEED)
res = HERE / 'results'
res.mkdir(exist_ok=True)
report = {}
t0 = time.perf_counter()
for method in METHODS:
    loader = student.build_loader(train['images'], 128, SEED)
    kw = dict(epochs=EPOCHS, lr=0.0002, seed=SEED, label_smooth=0.9)
    kw['grad_penalty_weight'] = GPW if method == 'Gradient Penalty' else 10.0
    print('====', method, 'epochs', EPOCHS, 'gpw', kw['grad_penalty_weight'], flush=True)
    G, D, gl, dl, dcl = student.train_gan(method, loader, **kw)
    torch.save(G.state_dict(), res / f'{method}_generator.pth')
    torch.save(D.state_dict(), res / f'{method}_discriminator.pth')
    report[method] = {'g_loss': [round(v, 4) for v in gl], 'd_loss': [round(v, 4) for v in dl], 'd_cls': [round(v, 4) for v in dcl]}
    print('done', method, 't', round(time.perf_counter() - t0, 1), 'final_g', round(gl[-1], 3), 'final_d', round(dl[-1], 3), flush=True)

(res / 'long_train_report.json').write_text(json.dumps(report, ensure_ascii=False))
print('ALL DONE', round(time.perf_counter() - t0, 1), flush=True)
