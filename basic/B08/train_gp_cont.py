"""B08 continue Gradient Penalty training from saved 60-epoch weights for extra epochs (GPW=1.0)."""
import os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
import student

torch.set_num_threads(int(os.environ.get('NT', '4')))
EPOCHS = int(os.environ.get('EPOCHS', '60'))
N = 12000; SEED = 42; GPW = 1.0
torch.manual_seed(SEED); np.random.seed(SEED)

train = dataset.load_benchmark(N, SEED)
loader = student.build_loader(train['images'], 128, SEED)
res = HERE / 'results'
G = student.Generator(); D = student.Discriminator()
G.load_state_dict(torch.load(res / 'Gradient Penalty_generator.pth', map_location='cpu'))
D.load_state_dict(torch.load(res / 'Gradient Penalty_discriminator.pth', map_location='cpu'))
print('resumed GP weights', flush=True)

criterion = nn.BCELoss()
optG = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))
t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    gs = []; ds = []
    for real, _ in loader:
        bs = real.size(0)
        real_label = torch.ones(bs, 1); fake_label = torch.zeros(bs, 1)
        z = torch.randn(bs, student.LATENT_DIM)
        fake = G(z)
        out_real = D(real); out_fake = D(fake.detach())
        loss_D_cls = (criterion(out_real, real_label) + criterion(out_fake, fake_label)) / 2
        loss_D = loss_D_cls + GPW * student.gradient_penalty(D, real, fake.detach())
        optD.zero_grad(); loss_D.backward(); optD.step()
        z = torch.randn(bs, student.LATENT_DIM)
        fake = G(z); out = D(fake)
        loss_G = criterion(out, real_label)
        optG.zero_grad(); loss_G.backward(); optG.step()
        gs.append(loss_G.item()); ds.append(loss_D.item())
    if ep % 10 == 0 or ep == 1:
        print(f'GP epoch {ep}/{EPOCHS} D={np.mean(ds):.4f} G={np.mean(gs):.4f} t={time.perf_counter()-t0:.0f}s', flush=True)
torch.save(G.state_dict(), res / 'Gradient Penalty_generator.pth')
torch.save(D.state_dict(), res / 'Gradient Penalty_discriminator.pth')
print('DONE GP', flush=True)
