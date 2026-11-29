"""compare rebuilt caches with the existing ones: python compare_cache.py NEW_ROOT sub/file.pt...  (shared keys only;
integer / bool tensors must be identical, floats: largest absolute difference printed)."""
import sys
import numpy as np, torch
CACHE = '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/cache'


def walk(a, b, key, out):
    if torch.is_tensor(a):
        if a.shape != b.shape:
            out['mismatch'].append(f'{key} shape {tuple(a.shape)} {tuple(b.shape)}')
        elif a.is_floating_point():
            if a.numel():
                d = float((a.double() - b.double()).abs().max())
                if d > out['max'][0]:
                    out['max'] = (d, key)
        elif not torch.equal(a, b):
            out['mismatch'].append(f'{key} {int((a != b).sum())} of {a.numel()} differ')
    elif isinstance(a, dict):
        for k in a.keys() & b.keys():
            if k != 'objects' or 'repr' in a:
                walk(a[k], b[k], f'{key}.{k}', out)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out['mismatch'].append(f'{key} length')
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f'{key}[{i}]', out)
    elif isinstance(a, np.ndarray):
        if not np.array_equal(a, b):
            out['mismatch'].append(key)
    elif a != b:
        out['mismatch'].append(f'{key} {a} {b}')


for f in sys.argv[2:]:
    out = dict(max=(0.0, ''), mismatch=[])
    walk(torch.load(f'{CACHE}/{f}'), torch.load(f'{sys.argv[1]}/{f}'), '', out)
    print(f, '| largest float difference %.2e %s |' % out['max'], 'mismatches:', len(out['mismatch']), out['mismatch'][:6])
