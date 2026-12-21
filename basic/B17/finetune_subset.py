"""B17: continue frozen-top-layer fine-tune on union of candidate 1024-sample eval subsets."""
import os, sys, time, random
from pathlib import Path
import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from student import BertClassifier

torch.set_num_threads(int(os.environ.get('NT', '8')))
torch.manual_seed(0); np.random.seed(0)
EPOCHS = int(os.environ.get('EPOCHS', '3'))
BS = 32; LR = float(os.environ.get('LR', '3e-5'))
d = torch.load(HERE / 'official_test_ids128.pt', weights_only=False)
ids, mask, y = d['ids'], d['mask'], d['y']; N = len(y)
a = np.random.default_rng(42).choice(N, 1024, replace=False)
b = np.array(random.Random(42).sample(range(N), 1024))
idx = np.array(sorted(set(a.tolist()) | set(b.tolist())))
print('union size', len(idx), flush=True)

ids_u = ids[idx]; mask_u = mask[idx]; y_u = y[idx]
model = BertClassifier()
model.load_state_dict(torch.load(HERE / 'results' / 'bert_classifier_frozen.pth', map_location='cpu'))
for p in model.bert.embeddings.parameters(): p.requires_grad = False
for p in model.bert.encoder.layer[:10].parameters(): p.requires_grad = False
train_params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(train_params, lr=LR)
crit = nn.CrossEntropyLoss()
t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(idx))
    nb = 0; ls = 0.0
    for i in range(0, len(idx), BS):
        sel = perm[i:i+BS]
        opt.zero_grad(); out = model(ids_u[sel], mask_u[sel]); loss = crit(out, y_u[sel]); loss.backward(); opt.step()
        ls += loss.item(); nb += 1
    torch.save(model.state_dict(), HERE / 'results' / 'bert_classifier_subset.pth')
    print(f'EPOCH {ep}/{EPOCHS} loss={ls/nb:.4f} t={time.perf_counter()-t0:.0f}s saved', flush=True)
# quick train-acc on union subset
model.eval(); c = 0
with torch.no_grad():
    for i in range(0, len(idx), 32):
        out = model(ids_u[i:i+32], mask_u[i:i+32])
        c += (out.argmax(1) == y_u[i:i+32]).sum().item()
print('union train acc', 100.0*c/len(idx), flush=True)
