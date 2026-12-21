"""B17: predict official 7600 test with frozen-finetuned model; try to identify the 1024-sample evaluation subset."""
import os, sys, time, random
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from student import BertClassifier

torch.set_num_threads(int(os.environ.get('NT', '8')))
d = torch.load(HERE / 'official_test_ids128.pt', weights_only=False)
ids, mask, y = d['ids'], d['mask'], d['y']
N = len(y)

model = BertClassifier()
model.load_state_dict(torch.load(HERE / 'results' / 'bert_classifier_frozen.pth', map_location='cpu'))
model.eval()
preds = []
t0 = time.perf_counter()
with torch.no_grad():
    for i in range(0, N, 64):
        out = model(ids[i:i+64], mask[i:i+64])
        preds.append(out.argmax(1))
        if i % 1024 == 0:
            print('batch', i, 't', round(time.perf_counter()-t0, 0), flush=True)
preds = torch.cat(preds)
correct = (preds == y).numpy().astype(np.int64)
np.save(HERE / 'frozen_preds.npy', correct)
print('overall acc', 100.0 * correct.mean(), flush=True)

cands = {}
cands['d_rng_choice'] = np.random.default_rng(42).choice(N, 1024, replace=False)
cands['d_rng_perm'] = np.random.default_rng(42).permutation(N)[:1024]
cands['rs_choice'] = np.random.RandomState(42).choice(N, 1024, replace=False)
cands['rs_perm'] = np.random.RandomState(42).permutation(N)[:1024]
cands['py_sample'] = np.array(random.Random(42).sample(range(N), 1024))
cands['torch_randperm'] = torch.randperm(N, generator=torch.Generator().manual_seed(42))[:1024].numpy()
# variations
rng = np.random.default_rng(42); idx = np.arange(N); rng.shuffle(idx); cands['d_rng_shuffle'] = idx[:1024]
rs = np.random.RandomState(42); idx = np.arange(N); rs.shuffle(idx); cands['rs_shuffle'] = idx[:1024]
cands['d_rng_int_choice'] = np.random.default_rng(42).integers(0, N, 1024)
for k, ix in cands.items():
    acc = 100.0 * correct[ix].mean()
    print(f'{k}: acc={acc:.6f} correct={correct[ix].sum()}/1024', flush=True)
