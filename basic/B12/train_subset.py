"""Subset trainer for B12 Transformer encoder (uses canonical vocab from full train.csv)."""
import sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import TransformerEncoder

N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
BS = 64
SEED = 42
torch.set_num_threads(4)

torch.manual_seed(SEED); np.random.seed(SEED)
train_df = pd.read_csv(dataset.DATA_PATH / "train.csv")
test_df = pd.read_csv(dataset.DATA_PATH / "test.csv")
vocab = dataset.build_vocab(train_df["text"])
print("vocab", len(vocab), "train rows", len(train_df), "test rows", len(test_df), flush=True)
sub = train_df.sample(n=min(N_TRAIN, len(train_df)), random_state=SEED).reset_index(drop=True)
train_ds = dataset.AGNewsDataset(sub, vocab)
test_ds = dataset.AGNewsDataset(test_df, vocab)
g = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True, generator=g)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

dev = torch.device("cpu")
model = TransformerEncoder(len(vocab)).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=dataset.LR)
crit = nn.CrossEntropyLoss()
print("params", sum(p.numel() for p in model.parameters()), flush=True)

def evaluate():
    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item(); total += y.size(0)
    return 100.0 * correct / total

t0 = time.perf_counter()
for epoch in range(1, EPOCHS + 1):
    model.train(); tl = 0.0
    for i, (x, y) in enumerate(train_loader):
        opt.zero_grad(); out = model(x); loss = crit(out, y); loss.backward(); opt.step()
        tl += loss.item()
        if i % 50 == 0:
            print(f"epoch {epoch} batch {i}/{len(train_loader)} loss {tl/(i+1):.4f} {time.perf_counter()-t0:.0f}s", flush=True)
    acc = evaluate()
    print(f"EPOCH {epoch}/{EPOCHS} loss={tl/len(train_loader):.4f} local_test_acc={acc:.2f}% elapsed={time.perf_counter()-t0:.0f}s", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    torch.save(model.state_dict(), HERE / "results" / "transformer_encoder.pth")
print("saved", HERE / "results" / "transformer_encoder.pth")
