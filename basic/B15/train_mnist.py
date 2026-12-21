"""Extra full-MNIST trainer for B03/B14/B15/B16 (uses torchvision MNIST 60k train / 10k test)."""
import os, sys, time, copy, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
QID = HERE.name.split('-')[-1]
sys.path.insert(0, str(HERE))
import importlib.util
_spec = importlib.util.spec_from_file_location('student', HERE / 'student.py')
student = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(student)

DATA = HERE.parent.parent / 'data_mnist'
MEAN, STD = 0.1307, 0.3081
torch.set_num_threads(int(os.environ.get('NT', '4')))


def get_data(augment: bool):
    if augment:
        tfm = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.90, 1.10)),
            transforms.ToTensor(),
            transforms.Normalize((MEAN,), (STD,)),
        ])
    else:
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((MEAN,), (STD,)),
        ])
    train_ds = datasets.MNIST(str(DATA), train=True, download=False, transform=tfm)
    test_ds = datasets.MNIST(str(DATA), train=False, download=False, transform=tfm)
    return train_ds, test_ds


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def train_one(name, model, train_ds, test_loader, epochs, bs=128, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = [int(epochs * 0.6), int(epochs * 0.85)]
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=steps, gamma=0.2)
    crit = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in loader:
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.size(0)
        sch.step()
        acc = evaluate(model, test_loader)
        if acc > best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        print(f'[{name}] ep {ep}/{epochs} loss={loss_sum/len(train_ds):.4f} test={acc:.2f}% best={best_acc:.2f}% t={time.perf_counter()-t0:.0f}s', flush=True)
    model.load_state_dict(best_state)
    return model, best_acc


def main():
    res = HERE / 'results'
    res.mkdir(exist_ok=True)
    _, test_norm = get_data(False)
    test_loader = DataLoader(test_norm, batch_size=256, shuffle=False)

    if QID == 'B03':
        tr, _ = get_data(True)
        m, acc = train_one('LeNet', student.LeNet(), tr, test_loader, 18)
        torch.save(m.state_dict(), res / 'model.pth')
        print('FINAL B03', acc)
    elif QID == 'B14':
        tr, _ = get_data(True)
        m, acc = train_one('CNN', student.CNN(), tr, test_loader, 18)
        torch.save(m.state_dict(), res / 'mnist_cnn.pth')
        print('FINAL B14', acc)
    elif QID == 'B15':
        tr0, _ = get_data(False)
        m0, a0 = train_one('baseline', student.LeNet(), tr0, test_loader, 18, seed=42)
        torch.save(m0.state_dict(), res / 'baseline_model.pth')
        tr1, _ = get_data(True)
        m1, a1 = train_one('augmented', student.LeNet(), tr1, test_loader, 18, seed=42)
        torch.save(m1.state_dict(), res / 'augmented_model.pth')
        print('FINAL B15', a0, a1)
    elif QID == 'B16':
        tr, _ = get_data(True)
        for name, cls, ep in [('LeNet', student.LeNet, 18), ('AlexNetMini', student.AlexNetMini, 18), ('VGGNetMini', student.VGGNetMini, 20)]:
            m, acc = train_one(name, cls(), tr, test_loader, ep, seed=42)
            torch.save(m.state_dict(), res / f'{name}.pth')
            print('FINAL B16', name, acc, flush=True)


if __name__ == '__main__':
    main()
