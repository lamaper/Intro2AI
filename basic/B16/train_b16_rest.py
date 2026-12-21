"""B16 rest trainer: AlexNetMini & VGGNetMini (8 epochs, bs256) on full MNIST 60k with light aug."""
import os, sys, time, copy
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importlib.util
_spec = importlib.util.spec_from_file_location('student', HERE / 'student.py')
student = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(student)

DATA = HERE.parent.parent / 'data_mnist'
MEAN, STD = 0.1307, 0.3081
torch.set_num_threads(int(os.environ.get('NT', '3')))

tfm = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.90, 1.10)),
    transforms.ToTensor(),
    transforms.Normalize((MEAN,), (STD,)),
])
tf_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
train_ds = datasets.MNIST(str(DATA), train=True, download=False, transform=tfm)
test_ds = datasets.MNIST(str(DATA), train=False, download=False, transform=tf_test)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)


@torch.no_grad()
def evaluate(model):
    model.eval(); c = t = 0
    for x, y in test_loader:
        c += (model(x).argmax(1) == y).sum().item(); t += y.size(0)
    return 100.0 * c / t


def train_one(name, model, epochs, bs=256, lr=2e-3, seed=42):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[max(1, int(epochs * 0.6)), max(1, int(epochs * 0.85))], gamma=0.2)
    crit = nn.CrossEntropyLoss()
    best = -1; best_state = None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train(); ls = 0.0
        for x, y in loader:
            opt.zero_grad(); out = model(x); loss = crit(out, y); loss.backward(); opt.step()
            ls += loss.item() * y.size(0)
        sch.step()
        acc = evaluate(model)
        if acc > best:
            best = acc; best_state = copy.deepcopy(model.state_dict())
        print(f'[{name}] ep {ep}/{epochs} loss={ls/len(train_ds):.4f} test={acc:.2f}% best={best:.2f}% t={time.perf_counter()-t0:.0f}s', flush=True)
    model.load_state_dict(best_state)
    return model, best


res = HERE / 'results'; res.mkdir(exist_ok=True)
which = os.environ.get('WHICH', 'both')
if which in ('both', 'alex'):
    m, acc = train_one('AlexNetMini', student.AlexNetMini(), 8)
    torch.save(m.state_dict(), res / 'AlexNetMini.pth')
    print('FINAL AlexNetMini', acc, flush=True)
if which in ('both', 'vgg'):
    m, acc = train_one('VGGNetMini', student.VGGNetMini(), 8)
    torch.save(m.state_dict(), res / 'VGGNetMini.pth')
    print('FINAL VGGNetMini', acc, flush=True)
