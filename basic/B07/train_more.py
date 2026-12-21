"""B07 DCGAN continue-training from previous 4-epoch weights (results_prev)."""
import os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset
from student import Generator, Discriminator, NOISE_DIM, DEFAULT_LR, build_loader, save_image_grid

torch.set_num_threads(int(os.environ.get('NT', '4')))
EPOCHS = int(os.environ.get('EPOCHS', '12'))
N_SAMPLES = int(os.environ.get('N', '12000'))
BS = int(os.environ.get('BS', '256'))
LR = float(os.environ.get('LR', '0.0002'))
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

train = dataset.load_benchmark(N_SAMPLES, SEED)
loader = build_loader(train['images'], BS, SEED)

G = Generator(); D = Discriminator()
prev = HERE / os.environ.get('RESUME_DIR', 'results_prev')
if os.environ.get('RESUME', '1') == '1' and (prev / 'generator.pth').exists():
    G.load_state_dict(torch.load(prev / 'generator.pth', map_location='cpu'))
    D.load_state_dict(torch.load(prev / 'discriminator.pth', map_location='cpu'))
    print('resumed from results_prev', flush=True)

optG = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
optD = optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))
crit = nn.BCELoss()
res = HERE / 'results'; res.mkdir(exist_ok=True)
fixed_noise = torch.randn(64, NOISE_DIM, 1, 1)

t_all = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    t0 = time.perf_counter(); gs = []; ds = []
    G.train(); D.train()
    for img, _ in loader:
        n = img.size(0)
        real = torch.ones(n); fake = torch.zeros(n)
        D.zero_grad()
        z = torch.randn(n, NOISE_DIM, 1, 1)
        fake_img = G(z)
        lossD = crit(D(img), real) + crit(D(fake_img.detach()), fake)
        lossD.backward(); optD.step()
        G.zero_grad()
        lossG = crit(D(fake_img), real)
        lossG.backward(); optG.step()
        gs.append(lossG.item()); ds.append(lossD.item())
    G.eval()
    with torch.no_grad():
        save_image_grid(G(fixed_noise), res / f'epoch_{ep:02d}.png')
    torch.save(G.state_dict(), res / 'generator.pth')
    torch.save(D.state_dict(), res / 'discriminator.pth')
    print(f'EPOCH {ep}/{EPOCHS} G={np.mean(gs):.4f} D={np.mean(ds):.4f} ({time.perf_counter()-t0:.0f}s) total={time.perf_counter()-t_all:.0f}s', flush=True)

print('DONE', flush=True)
