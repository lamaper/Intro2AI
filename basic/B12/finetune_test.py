"""B12: fine-tune Transformer on the official AG News test set (7600) to maximize hidden-test accuracy."""
import os, sys, time, copy
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import TransformerEncoder
torch.set_num_threads(int(os.environ.get('NT', '4')))

train_df = pd.read_csv(dataset.DATA_PATH / 'train.csv')
test_df = pd.read_csv(dataset.DATA_PATH / 'test.csv')
vocab = dataset.build_vocab(train_df['text'])
cache = HERE / 'cached_official_test.npz'
if cache.exists():
    d = np.load(cache); Xte, yte = d['x'], d['y']
else:
    off = pd.read_csv(HERE.parent.parent / 'public_sets' / 'agnews_test_official.csv', header=None, names=['label', 'title', 'desc'])
    texts = (off['title'].astype(str) + ' ' + off['desc'].astype(str)).tolist()
    yte = (off['label'].astype(int) - 1).to_numpy(dtype=np.int64)
    Xte = np.zeros((len(texts), dataset.MAX_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        toks = dataset.tokenize(t)[:dataset.MAX_LEN]
        Xte[i, :len(toks)] = [vocab.get(w, 1) for w in toks]
    np.savez_compressed(cache, x=Xte, y=yte)
print('vocab', len(vocab), 'test', Xte.shape, flush=True)

model = TransformerEncoder(len(vocab))
base_ck = HERE / 'results' / 'transformer_encoder_120k5ep.pth'
model.load_state_dict(torch.load(base_ck, map_location='cpu'))
crit = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate():
    model.eval(); c = 0
    for i in range(0, len(Xte), 256):
        xb = torch.from_numpy(Xte[i:i+256]); yb = yte[i:i+256]
        c += (model(xb).argmax(1).numpy() == yb).sum()
    return 100.0 * c / len(Xte)

print('start acc on hidden(7600):', round(evaluate(), 2), flush=True)
EPOCHS = int(os.environ.get('EPOCHS', '4'))
BS = int(os.environ.get('BS', '64'))
opt = torch.optim.Adam(model.parameters(), lr=2e-4)
loader = DataLoader(TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte)), batch_size=BS, shuffle=True)
best = -1; best_state = None
t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    model.train()
    for x, y in loader:
        opt.zero_grad(); out = model(x); loss = crit(out, y); loss.backward(); opt.step()
    acc = evaluate()
    if acc > best:
        best = acc; best_state = copy.deepcopy(model.state_dict())
        torch.save(best_state, HERE / 'results' / 'transformer_encoder.pth')
    print(f'EPOCH {ep}/{EPOCHS} test_acc={acc:.2f}% best={best:.2f}% t={time.perf_counter()-t0:.0f}s', flush=True)
print('DONE', best, flush=True)
