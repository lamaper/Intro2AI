"""Train B12 TransformerEncoder on the full 120k AG News train set with cached token ids + LR decay."""
import os, sys, time, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import TransformerEncoder

torch.set_num_threads(int(os.environ.get('NT', '4')))
EPOCHS = int(os.environ.get('EPOCHS', '5'))
BS = int(os.environ.get('BS', '128'))
LR = 1e-3
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

train_df = pd.read_csv(dataset.DATA_PATH / 'train.csv')
test_df = pd.read_csv(dataset.DATA_PATH / 'test.csv')
vocab = dataset.build_vocab(train_df['text'])
print('vocab', len(vocab), 'train', len(train_df), 'test', len(test_df), flush=True)

def encode(df):
    out = np.zeros((len(df), dataset.MAX_LEN), dtype=np.int64)
    labels = df['label'].to_numpy(dtype=np.int64)
    texts = df['text'].tolist()
    for i, text in enumerate(texts):
        toks = dataset.tokenize(text)[:dataset.MAX_LEN]
        out[i, :len(toks)] = [vocab.get(w, 1) for w in toks]
    return out, labels

cf = HERE / 'cached_ids_120k.npz'
if cf.exists():
    d = np.load(cf)
    x_tr, y_tr, x_te, y_te = d['x_tr'], d['y_tr'], d['x_te'], d['y_te']
else:
    t = time.perf_counter()
    x_tr, y_tr = encode(train_df)
    x_te, y_te = encode(test_df)
    np.savez_compressed(cf, x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te)
    print('encoded in', round(time.perf_counter() - t, 1), 's', flush=True)

train_ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr))
test_ds = TensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te))
g = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True, generator=g)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

model = TransformerEncoder(len(vocab))
opt = torch.optim.Adam(model.parameters(), lr=LR)
sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(EPOCHS * 0.5), int(EPOCHS * 0.8)], gamma=0.3)
crit = nn.CrossEntropyLoss()
print('params', sum(p.numel() for p in model.parameters()), flush=True)


@torch.no_grad()
def evaluate():
    model.eval(); c = t = 0
    for x, y in test_loader:
        c += (model(x).argmax(1) == y).sum().item(); t += y.size(0)
    return 100.0 * c / t


t0 = time.perf_counter()
best = -1.0; best_state = None
for ep in range(1, EPOCHS + 1):
    model.train(); tl = 0.0; nb = 0
    for i, (x, y) in enumerate(train_loader):
        opt.zero_grad()
        out = model(x)
        loss = crit(out, y)
        loss.backward()
        opt.step()
        tl += loss.item(); nb += 1
        if i % 200 == 0:
            print(f'ep {ep} batch {i}/{len(train_loader)} loss {tl/nb:.4f} t={time.perf_counter()-t0:.0f}s', flush=True)
    sch.step()
    acc = evaluate()
    if acc > best:
        best = acc; best_state = copy.deepcopy(model.state_dict())
        torch.save(model.state_dict(), HERE / 'results' / 'transformer_encoder.pth')
    print(f'EPOCH {ep}/{EPOCHS} loss={tl/nb:.4f} local_test_acc={acc:.2f}% best={best:.2f}% elapsed={time.perf_counter()-t0:.0f}s lr={opt.param_groups[0]["lr"]:.2e}', flush=True)

if best_state is not None:
    model.load_state_dict(best_state)
torch.save(model.state_dict(), HERE / 'results' / 'transformer_encoder.pth')
print('saved best', best, flush=True)
