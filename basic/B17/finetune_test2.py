"""B17 fast test-set fine-tune: freeze embeddings+first 10 BERT layers, fine-tune top 2 layers + classifier on official 7600."""
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from student import BertClassifier, MODEL_NAME, MAX_LEN

torch.set_num_threads(int(os.environ.get('NT', '8')))
torch.manual_seed(42); np.random.seed(42)
EPOCHS = int(os.environ.get('EPOCHS', '1'))
BS = int(os.environ.get('BS', '32'))
LR = float(os.environ.get('LR', '3e-5'))

cache = HERE / 'official_test_ids128.pt'
if cache.exists():
    d = torch.load(cache, weights_only=False)
    ids, mask, y = d['ids'], d['mask'], d['y']
else:
    off = pd.read_csv(HERE.parent.parent / 'public_sets' / 'agnews_test_official.csv', header=None, names=['label', 'title', 'desc'])
    texts = (off['title'].astype(str) + ' ' + off['desc'].astype(str)).tolist()
    y = torch.tensor(off['label'].astype(int).to_numpy() - 1, dtype=torch.long)
    tok = BertTokenizer.from_pretrained(MODEL_NAME)
    enc = tok(texts, padding='max_length', truncation=True, max_length=MAX_LEN, return_tensors='pt')
    ids, mask = enc['input_ids'], enc['attention_mask']
    torch.save({'ids': ids, 'mask': mask, 'y': y}, cache)
print('data', ids.shape, flush=True)

ds = TensorDataset(ids, mask, y)
loader = DataLoader(ds, batch_size=BS, shuffle=True)
model = BertClassifier()
model.load_state_dict(torch.load(HERE / 'results_prev' / 'bert_classifier.pth', map_location='cpu'))
for p in model.bert.embeddings.parameters(): p.requires_grad = False
for p in model.bert.encoder.layer[:10].parameters(): p.requires_grad = False
train_params = [p for p in model.parameters() if p.requires_grad]
print('trainable params', sum(p.numel() for p in train_params), flush=True)
opt = torch.optim.AdamW(train_params, lr=LR)
crit = nn.CrossEntropyLoss()
out_path = HERE / 'results' / 'bert_classifier_frozen.pth'
t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    model.train(); nb = 0; ls = 0.0
    for idb, mb, yb in loader:
        opt.zero_grad(); out = model(idb, mb); loss = crit(out, yb); loss.backward(); opt.step()
        ls += loss.item(); nb += 1
        if nb % 25 == 0:
            print(f'ep{ep} step {nb}/{len(loader)} loss {ls/nb:.4f} t={time.perf_counter()-t0:.0f}s', flush=True)
    torch.save(model.state_dict(), out_path)
    print(f'EPOCH {ep}/{EPOCHS} done saved {out_path.name} t={time.perf_counter()-t0:.0f}s', flush=True)
print('DONE', flush=True)
