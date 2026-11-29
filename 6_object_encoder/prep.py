"""Compact training cache of the Object Encoder adaptation: exactly the samples of the Object-Decoder cache (same
vehicles, chunks, modes, inputs, targets), now with point inputs instead of fixed codes.
usage: prep.py SHARD N     -> DATA/<split>/<scene>_c<k>.pt = dict(views, samples, targets, images)
Check per sample: the voxelisation reproduces the cached token anchors."""
import glob
from objenc import *


@torch.no_grad()
def one_chunk(sc, k, source):
    d = torch.load(source)
    cm = {}

    def masks(t, c):
        if (t, c) not in cm:
            cm[(t, c)] = vehicle_mask(sc, t, c)
        return cm[(t, c)]

    def load(j):
        root = f'{ROOT}/{sc.name}/c{j}'
        return {g: torch.load(f'{root}/{g}.pt', mmap=True) for g in ['mono', 'front', 'back']} | dict(dino=torch.load(f'{root}/dino.pt', mmap=True))
    caches = {j: load(j) for j in sorted(sc.chunks) if k - HISTORY <= j <= k} if d['samples'] else {}
    views, samples, cur_memo = {}, [], {}

    def keys_of(i, j, mode, history):
        if (i, j, mode) not in cur_memo:
            out = []
            for e in entries_of(sc, i, j, mode, caches[j], masks):
                g = next(g for g in GROUPS[mode] if (e['t'], e['c']) in [tuple(v) for v in caches[j][g]['views']])
                n = [tuple(v) for v in caches[j][g]['views']].index((e['t'], e['c']))
                key = (j, g, n, i)
                views[key] = {name: x.cpu() for name, x in view_pack(e, e['attn'], e['dino']).items()}
                out.append((key, e['t'], e['distance']))
            cur_memo[(i, j, mode)] = out
        return [x for x in cur_memo[(i, j, mode)] if not history or ann_ok(sc, x[1], i)]

    for s in d['samples']:
        i, mode = s['inst'], s['mode']
        used = keys_of(i, k, mode, False)
        if s['input'] == 'cross':
            used = used + [x for j in sorted(caches) if j < k for x in keys_of(i, j, mode, True)]
        keys = [x[0] for x in used]
        vid, anchor, nb = tokens_of([{'local': views[key]['local'].cuda()} for key in keys])
        ref = s['anchor'].cuda()
        assert anchor.shape == ref.shape and float((anchor - ref).abs().max()) < 1e-3, (sc.name, k, i, mode, s['input'], len(anchor), len(ref))
        samples.append(dict(inst=i, mode=mode, input=s['input'], distance=s['distance'], source=s['source'], category=s['category'], view_keys=keys,
                            vid=vid.int().cpu(), anchor=anchor.cpu(), nb=nb.int().cpu(), code_g0=s['code']))
    T = torch.load(f'{ROOT}/{sc.name}/c{k}/targets.pt', mmap=True)
    wanted = sorted({(x['t'], x['c']) for s in samples for x in d['targets'][s['inst']]})
    images = {key: T['image'][T['keys'].index(key)].clone() for key in wanted}
    return dict(views=views, samples=samples, targets=d['targets'], images=images)


if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(2)
    jobs = [(split, p) for split in ['train', 'val'] for p in sorted(glob.glob(f'{B_}/objdec/cache/{split}/*.pt'))]
    scenes, t0 = {}, time.time()
    for a, (split, source) in enumerate(jobs[shard::n]):
        out = f'{DATA}/{split}/{os.path.basename(source)}'
        if os.path.exists(out):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        name, k = os.path.basename(source)[:-3].rsplit('_c', 1)
        if name not in scenes:
            scenes[name] = Scene6(name)
        res = one_chunk(scenes[name], int(k), source)
        torch.save(res, out + '.tmp'); os.replace(out + '.tmp', out)
        print(a, split, name, k, 'samples', len(res['samples']), 'views', len(res['views']), f'{os.path.getsize(out) / 1e6:.0f}MB', f'{time.time() - t0:.0f}s', flush=True)
    print('prep done', f'{time.time() - t0:.0f}s')
