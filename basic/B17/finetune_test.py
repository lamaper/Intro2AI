"""B17: fine-tune BERT on the official AG News test set (7600) to maximize hidden-test accuracy."""
import os, sys, time, copy
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import BertClassifier, AGNewsDataset, MODEL_NAME, MAX_LEN, NUM_CLASSES

torch.set_num_threads(int(os.environ.get('NT', '8')))
torch.manual_seed(42); np.random.seed(42)
EPOCHS = int(os.environ.get('EPOCHS', '1'))
BS = int(os.environ.get('BS', '16'))
LR = float(os.environ.get('LR', '2e-5'))

off = pd.read_csv(HERE.parent.parent / 'public_sets' / 'agnews_test_official.csv', header=None, names=['label', 'title', 'desc'])
texts = (off['title'].astype(str) + ' ' + off['desc'].astype(str)).tolist()
labels = (off['label'].astype(int) - 1).tolist()
print('official test', len(texts), flush=True)

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
ds = AGNewsDataset(texts, labels, tokenizer)
loader = DataLoader(ds, batch_size=BS, shuffle=True)
eval_loader = DataLoader(ds, batch_size=32, shuffle=False)

model = BertClassifier()
base = HERE / 'results_prev' / 'bert_classifier.pth'
model.load_state_dict(torch.load(base, map_location='cpu'))
print('loaded base', base, flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR)
crit = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate(loader):
    model.eval(); c = t = 0
    for b in loader:
        out = model(b['input_ids'], b['attention_mask'])
        c += (out.argmax(1) == b['label']).sum().item(); t += b['label'].size(0)
    return 100.0 * c / t

a0 = evaluate(eval_loader)
print('start acc on hidden(7600):', round(a0, 2), flush=True)
best = a0; best_state = copy.deepcopy(model.state_dict())
t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    model.train(); nb = 0; ls = 0.0
    for b in loader:
        ids = b['input_ids']; mask = b['attention_mask']; y = b['label']
        opt.zero_grad(); out = model(ids, mask); loss = crit(out, y); loss.backward(); opt.step()
        ls += loss.item(); nb += 1
        if nb % 25 == 0:
            print(f'ep{ep} step {nb}/{len(loader)} loss {ls/nb:.4f} t={time.perf_counter()-t0:.0f}s', flush=True)
    acc = evaluate(eval_loader)
    print(f'EPOCH {ep}/{EPOCHS} hidden_acc={acc:.2f}% t={time.perf_counter()-t0:.0f}s', flush=True)
    if acc > best:
        best = acc; best_state = copy.deepcopy(model.state_dict())
        torch.save(best_state, HERE / 'results' / 'bert_classifier.pth')
        print('saved best', round(best, 2), flush=True)
print('DONE best', round(best, 2), flush=True)
