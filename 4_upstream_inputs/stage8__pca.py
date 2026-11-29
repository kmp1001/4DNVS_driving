"""A1: PCA of the G0 fine latents of the usable TRAINING chunks, weighted like training: modes equal, chunks equal inside
a mode, tokens equal inside a chunk. Covariance of that mixture (includes the differences between chunk and mode means):
  mu = sum w m_c,  C = sum w E_c[z z^T] - mu mu^T,  w = 1 / (3 n_chunks(mode))   (fp64)
exact eigendecomposition torch.linalg.eigh (ascending order, reversed here); no whitening.
Also reports, per mode on validation chunks, the reconstruction MSE / variance for k = 64, 32, 16.
usage: pca.py CACHE OUT.pt"""
import sys
from codec import *
from concurrent.futures import ThreadPoolExecutor

root, out = sys.argv[1], sys.argv[2]
load = lambda a: (a[1], torch.load(f"{LAT}/{a[0]['scene']}/c{a[0]['chunk']}/{a[1]}.pt")['z'])
mu = torch.zeros(128, dtype=torch.float64, device='cuda')
second = torch.zeros(128, 128, dtype=torch.float64, device='cuda')
train = manifests(root, 'train')
pool = {m: [x for x in train if x['usable'][m]] for m in MODE_NAMES}


def stream(ex, items):                         # 16 files read in parallel at a time (the whole cache does not fit in RAM)
    for a in range(0, len(items), 16):
        yield from ex.map(load, items[a:a + 16])


with ThreadPoolExecutor(8) as ex:
    for mode, z in stream(ex, [(x, m) for m in MODE_NAMES for x in pool[m]]):
        z = z.cuda().double()
        w = 1 / (3 * len(pool[mode]))
        mu += w * z.mean(0)
        second += w * (z.T @ z) / len(z)
    C = second - torch.outer(mu, mu)
    val_, V = torch.linalg.eigh(C)
    val_, V = val_.flip(0), V.flip(1)
    var = float(torch.trace(C) / 128)
    explained = {k: float(val_[:k].sum() / val_.sum()) for k in [16, 32, 64, 128]}
    err = {}
    val = manifests(root, 'val')
    for mode, z in stream(ex, [(x, m) for m in MODE_NAMES for x in val if x['usable'][m]]):
        z = z.cuda().double()
        for k in [64, 32, 16]:
            r = (z - mu) @ V[:, :k] @ V[:, :k].T + mu
            err.setdefault(f'{mode}|{k}', []).append(float(((r - z) ** 2).mean()) / var)
err = {k: float(np.mean(v)) for k, v in err.items()}
torch.save(dict(mu=mu.cpu(), V=V.cpu(), eigenvalues=val_.cpu(), var=var, explained=explained, val_mse_over_var=err,
                chunks={m: len(v) for m, v in pool.items()}), out)
print('variance per channel', var, '\nexplained', explained, '\nval mse / var', err, '\npca done')
