"""Offline cache of the vehicle samples: frozen G0 + PCA-16 codes of the stride-1 object-local points, and the
supervision targets.   usage: prep.py SHARD N
Scenes: the 32 training scenes (all vehicle instances) and, for the FIXED validation set, 12 other validation vehicles
(never the 12 evaluation vehicles): highest score first among the round-1 candidates, at most 2 per scene. No test scene.
Per (instance, chunk, mode mono / multi): input 'cur' = source views of the chunk; 'cross' = those plus the source views
of up to 2 earlier chunks, only keyframes whose annotation has visibility >= 3 and >= 10 LiDAR points.
Targets of a chunk (all six cameras, keyframes and mid sweeps): mask >= 400 px, annotation visibility >= 3 and >= 10
LiDAR points (at the keyframe, for a sweep the preceding one), >= 200 eroded foreground px.
Writes CACHE/<split>/<scene>_c<k>.pt = dict(samples, targets, no_evidence)."""
from common import *


def chosen_val():
    s = json.load(open(f'{B_}/dynamic_check/results/selection.json'))
    used = {c['inst'] for c in s['chosen']}
    out, per = [], {}
    for c in sorted(s['candidates'], key=lambda c: -c['score']):
        if c['inst'] not in used and per.get(c['scene'], 0) < 2 and len(out) < 12:
            out.append(c); per[c['scene']] = per.get(c['scene'], 0) + 1
    return out


@torch.no_grad()
def one_chunk(sc, k, split, wanted, g0, pca):
    cache_masks = {}

    def masks(t, c):
        if (t, c) not in cache_masks:
            cache_masks[(t, c)] = vehicle_mask(sc, t, c)
        return cache_masks[(t, c)]

    def load(j):
        d = f'{ROOT}/{sc.name}/c{j}'
        return {g: torch.load(f'{d}/{g}.pt') for g in ['mono', 'front', 'back']} | dict(dino=torch.load(f'{d}/dino.pt'))

    kfs = sc.chunks[k]
    keys = [(t, c, t) for t in kfs for c in range(6)] + [(500 + t, c, t) for t in kfs[:-1] if t in sc.meta['sweeps'] for c in range(6)]
    targets = {}
    for t, c, kf in keys:
        for i, m in masks(t, c).items():
            if (wanted is not None and i not in wanted) or int(m.sum()) < MIN_PX or not ann_ok(sc, kf, i):
                continue
            box = box_at(sc.meta['boxes'], i, sc.time(t, c))
            if box is None:
                continue
            fg, bg = supervision_masks(sc, i, t, c, m)
            if int(fg.sum()) < 200:
                continue
            R, co = R_t(box, sc.origin)
            w2c, K = real_cam(sc, t, c, sc.origin)
            targets.setdefault(i, []).append(dict(t=t, c=c, R=R.cpu(), co=co.cpu(), w2c=w2c.cpu(), K=K.cpu(),
                                                  mask=torch.from_numpy(np.packbits(m.cpu().numpy())),
                                                  fg=torch.from_numpy(np.packbits(fg.cpu().numpy())), bg=torch.from_numpy(np.packbits(bg.cpu().numpy()))))
    samples, none = [], []
    if not targets:
        return dict(samples=samples, targets=targets, no_evidence=none)
    caches = {j: load(j) for j in sorted(sc.chunks) if k - HISTORY <= j <= k}
    for i in targets:
        for mode in ['mono', 'multi']:
            cur = entries_of(sc, i, k, mode, caches[k], masks)
            if not cur:
                none.append(dict(inst=i, mode=mode, targets=len(targets[i])))
                continue
            hist = [e for j in caches if j < k for e in entries_of(sc, i, j, mode, caches[j], masks) if ann_ok(sc, e['t'], i)]
            for name, entries in [('cur', cur)] + ([('cross', cur + hist)] if hist else []):
                d, p = g0_input(entries)
                if d is None:
                    none.append(dict(inst=i, mode=mode, input=name, targets=len(targets[i]), reason='fewer than 16 tokens'))
                    continue
                z, anchor = g0.encode(d, None)
                code = (z - pca['mu'].cuda().float()) @ pca['V'][:, :16].cuda().float()
                vox = torch.floor(anchor / VOXEL).int()
                samples.append(dict(inst=i, mode=mode, input=name, code=code.cpu(), anchor=anchor.cpu(), voxel=vox.cpu(), points=len(p['X']),
                                    distance=float(np.median([e['distance'] for e in cur])), source=sorted({(e['t'], e['c']) for e in cur}),
                                    category=sc.meta['instances'][i]['category'], moving=sc.meta['instances'][i]['moving']))
    return dict(samples=samples, targets=targets, no_evidence=none)


if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    g0, pca = load_g0(), torch.load(PCA)
    val = chosen_val()
    if shard == 0:
        json.dump(val, open(f'{OD}/results/fixed_val_vehicles.json', 'w'), indent=1)
    jobs = [('train', m['scene'], m['chunk'], None) for m in manifests(ROOT, 'train')]
    have = {(m['scene'], m['chunk']) for m in manifests(ROOT, 'val')}
    jobs += [('val', s, k, {c['inst'] for c in val if c['scene'] == s}) for s, k in sorted({(c['scene'], k) for c in val for k in c['chunks']}) if (s, k) in have]
    scenes, t0 = {}, time.time()
    for a, (split, name, k, wanted) in enumerate(jobs[shard::n]):
        out = f'{CACHE}/{split}/{name}_c{k}.pt'
        if os.path.exists(out):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if name not in scenes:
            scenes[name] = Scene6(name)
        res = one_chunk(scenes[name], k, split, wanted, g0, pca)
        torch.save(res, out + f'.{shard}.tmp'); os.replace(out + f'.{shard}.tmp', out)
        print(a, split, name, k, 'samples', len(res['samples']), 'instances', len(res['targets']), f'{time.time() - t0:.0f}s', flush=True)
    print('prep done', f'{time.time() - t0:.0f}s')
