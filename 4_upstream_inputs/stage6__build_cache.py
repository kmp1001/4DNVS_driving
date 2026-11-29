"""Training cache for train / val chunks.  usage: build_cache.py ROOT SCENE [SCENE ...]
ROOT/<scene>/c<k>/   (written as c<k>.tmp, verified, then renamed; a finished chunk has manifest.json and is skipped)
  dino.pt            DINO-0 tokens per camera image [8 keyframes, 6 cams, 777, 1024] fp16
  mono|front|back.pt views, attn (Frame-4+Global-11, fp16), depth (fp32, predicted units), view_scale (S1 of the group,
                     scripts/geometry.py), static (packed non-sky & dynamic logit < 0.5), predicted w2c / K, info
  knn_<mode>.pt      fine-token neighbour indices [N,16] int32 (mode mono / 3view / 6view)
  targets.pt         every supervision view: 8 keyframes and 7 in-between sweeps of all 6 cameras: image uint8,
                     w2c / K (scene frame), static_eval mask (packed), sparse LiDAR (keyframes), and for the cameras that
                     are not an input of mono / 3view: per pixel the number of input keyframes that reliably observe it
  manifest.json      file sizes, sha256, reliable pixel counts per target, flags
Reliable observation of a target pixel (static_eval, map depth z_t <= 80 m; where the keyframe LiDAR has a return at the
pixel it must agree with z_t within 5 %): input view j sees its 3D point if it projects inside with 1 < z <= 80, the
input map depth at that pixel agrees TWO-SIDED, |z - z_map_j| <= 0.05 z + 0.3 m (surface consistency), the input pixel is
not on a moving instance, and the angle between the target ray and the ray from camera j is <= 60 deg. Counted: distinct
keyframes. Main supervision threshold: >= 2. No model prediction is used."""
import hashlib, shutil, sys, time
from geometry import *
from s3t2_static import map_depth

NON_INPUT = {'mono': [1, 2, 3, 4, 5], '3view': [3, 4, 5]}
INPUT_CAMS = {'mono': [0], '3view': [0, 1, 2], '6view': [0, 1, 2, 3, 4, 5]}


@torch.no_grad()
def targets_of(sc, kfs):
    cloud = torch.from_numpy(np.load(f'{sc.dir}/lidar_map.npy')).cuda()
    keys = [(t, c) for t in kfs for c in range(6)] + [(500 + t, c) for t in kfs[:-1] if t in sc.meta['sweeps'] for c in range(6)]
    inputs = {}                                                   # input keyframe views: (w2c global, K, map depth, moving)
    for t in kfs:
        for c in range(6):
            w2c, K = real_cam(sc, t, c, sc.origin)
            inputs[(t, c)] = (w2c, K, map_depth(cloud, w2c, K, H_, W_), masks_of(sc, t, c)['moving'])
    out = dict(keys=keys, image=[], static=[], w2c=[], K=[], lidar_idx=[], lidar_z=[])
    rel = {m: {} for m in NON_INPUT}
    stats = []
    for t, c in keys:
        msk = masks_of(sc, t, c)
        w2c, K = sc.cam(t, c)
        out['image'].append((sc.image(t, c) * 255).round().byte())
        out['static'].append(torch.from_numpy(np.packbits(msk['static_eval'].cpu().numpy())))
        out['w2c'].append(w2c.cpu()); out['K'].append(K.cpu())
        lid = sc.lidar_depth(t, c).cuda() if t < 500 else None
        if lid is None:
            out['lidar_idx'].append(torch.zeros(0, dtype=torch.int32)); out['lidar_z'].append(torch.zeros(0))
        else:
            i = torch.nonzero(lid.flatten() > 0)[:, 0]
            out['lidar_idx'].append(i.int().cpu()); out['lidar_z'].append(lid.flatten()[i].cpu())
        s = dict(t=t, c=c, static_px=int(msk['static_eval'].sum()))
        modes = [m for m, cams in NON_INPUT.items() if c in cams]
        if modes:
            w2c_g, K_g = real_cam(sc, t, c, sc.origin)
            z = map_depth(cloud, w2c_g, K_g, H_, W_)
            ok = msk['static_eval'] & torch.isfinite(z)
            if lid is not None:
                ok &= ~((lid > 0) & ((lid - z).abs() > 0.05 * z))
            y, x = torch.nonzero(ok, as_tuple=True)
            c2w = torch.linalg.inv(w2c_g.double()).float()
            cam = torch.stack([(x + 0.5 - K_g[0, 2]) / K_g[0, 0], (y + 0.5 - K_g[1, 2]) / K_g[1, 1], torch.ones_like(x, dtype=torch.float32)], 1) * z[y, x][:, None]
            X = cam @ c2w[:3, :3].T + c2w[:3, 3]
            ray = F.normalize(X - c2w[:3, 3], dim=1)
            for m in modes:
                count = torch.zeros(len(X), dtype=torch.uint8, device='cuda')
                for tj in kfs:
                    seen = torch.zeros(len(X), dtype=torch.bool, device='cuda')
                    for cj in INPUT_CAMS[m]:
                        wj, Kj, zj, mov = inputs[(tj, cj)]
                        q = X @ wj[:3, :3].T + wj[:3, 3]
                        p = q @ Kj.T
                        u = (p[:, 0] / p[:, 2].clamp(min=1e-3)).floor().long(); v = (p[:, 1] / p[:, 2].clamp(min=1e-3)).floor().long()
                        inside = (q[:, 2] > 1) & (q[:, 2] <= 80) & (u >= 0) & (u < W_) & (v >= 0) & (v < H_)
                        u, v = u.clamp(0, W_ - 1), v.clamp(0, H_ - 1)
                        cj_w = torch.linalg.inv(wj.double()).float()[:3, 3]
                        angle_ok = (ray * F.normalize(X - cj_w, dim=1)).sum(1) >= 0.5          # cos 60 deg
                        zs = zj[v, u]
                        seen |= inside & torch.isfinite(zs) & ((q[:, 2] - zs).abs() <= 0.05 * q[:, 2] + 0.3) & ~mov[v, u] & angle_ok
                    count += seen.byte()
                img = torch.zeros(H_, W_, dtype=torch.uint8, device='cuda')
                img[y, x] = count
                rel[m][len(out['image']) - 1] = img.cpu()
                s[f'{m}_ge1'], s[f'{m}_ge2'] = int((img >= 1).sum()), int((img >= 2).sum())
        stats.append(s)
    out['image'] = torch.stack(out['image']); out['static'] = torch.stack(out['static'])
    out['w2c'] = torch.stack(out['w2c']); out['K'] = torch.stack(out['K'])
    for m in NON_INPUT:
        idx = sorted(rel[m])
        out[f'reliable_{m}_targets'] = idx
        out[f'reliable_{m}'] = torch.stack([rel[m][i] for i in idx])
    return out, stats


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def done(d):
    if not os.path.exists(f'{d}/manifest.json'):
        return False
    m = json.load(open(f'{d}/manifest.json'))
    return all(os.path.exists(f'{d}/{n}') and os.path.getsize(f'{d}/{n}') == f['bytes'] for n, f in m['files'].items())


if __name__ == '__main__':
    root = sys.argv[1]
    model = load_model('waymo')
    split_of = {x['scene'].replace('scene-', 'nus_'): k for k, v in json.load(open(f'{S6}/data/splits_v2.json')).items() for x in v}
    for name in sys.argv[2:]:
        assert split_of[name] in ('train', 'val'), 'the test split stays isolated'
        sc = Scene6(name)
        for k, kfs in sc.chunks.items():
            final, tmp = f'{root}/{name}/c{k}', f'{root}/{name}/c{k}.tmp'
            if done(final):
                continue
            t0 = time.time()
            shutil.rmtree(tmp, ignore_errors=True)           # only this chunk's own unfinished temporary directory
            os.makedirs(tmp)
            dino = torch.zeros(8, 6, GH * GW, 1024, dtype=torch.float16)
            infos = {}
            for group, cams in GROUP_CAMS.items():
                P, vs, info = encode_group(model, sc, kfs, cams, keep_tokens=True)
                tok = {}
                for views, G in P['G']:
                    for i, v in enumerate(views):
                        tok[v] = (G['dino0'][i], G['attn'][i])
                if group != 'mono':
                    for t, c in P['views']:
                        dino[kfs.index(t), c] = tok[(t, c)][0].half()
                attn = torch.stack([tok[v][1] for v in P['views']]).half()
                static = (P['bg'][0] & (P['dy'][0] < 0.5)).cpu().numpy()
                torch.save(dict(views=P['views'], attn=attn, depth=P['depth'].float().cpu().clone(), view_scale=vs.cpu(),
                                static=torch.from_numpy(np.packbits(static)), w2c=P['w2c'].cpu().clone(), K=P['K'].cpu().clone(), info=info),
                           f'{tmp}/{group}.pt')
                infos[group] = info
                del P, tok, attn
                torch.cuda.empty_cache()
            torch.save(dino, f'{tmp}/dino.pt')
            tokens = {}
            for mode in MODES:
                d = build(sc, k, mode, load_cache(name, f'{k}.tmp', mode, root), knn_fine=False)
                nb = knn(d['anchor'], d['anchor'], K_NB, chunk=1000)[1]
                torch.save(nb.int().cpu(), f'{tmp}/knn_{mode}.pt')
                tokens[mode] = dict(points=d['points'], fine=len(d['cnt']), g1=len(coarse_of(d, 1.5)['anchor']))
                del d, nb
                torch.cuda.empty_cache()
            T, stats = targets_of(sc, kfs)
            torch.save(T, f'{tmp}/targets.pt')
            del T
            files = {}
            for n in sorted(os.listdir(tmp)):
                x = torch.load(f'{tmp}/{n}', mmap=True)                          # readable, expected content
                if n == 'dino.pt':
                    assert x.shape == (8, 6, GH * GW, 1024) and bool(torch.isfinite(x).all())
                elif n in ('mono.pt', 'front.pt', 'back.pt'):
                    assert bool(torch.isfinite(x['attn']).all() and torch.isfinite(x['depth']).all() and (x['view_scale'] > 0).all())
                files[n] = dict(bytes=os.path.getsize(f'{tmp}/{n}'), sha256=sha(f'{tmp}/{n}'))
            usable = {m: all(infos[g]['reliable'] for g in gs) for m, gs in MODES.items()}      # unreliable group: mode not trained
            json.dump(dict(scene=name, chunk=k, split=split_of[name], files=files, info=infos, usable=usable, tokens=tokens, targets=stats,
                           seconds=time.time() - t0), open(f'{tmp}/manifest.json', 'w'))
            shutil.rmtree(final, ignore_errors=True)         # an earlier incomplete result of this chunk
            os.rename(tmp, final)
            print(name, k, f'{time.time() - t0:.0f}s', {m: v['fine'] for m, v in tokens.items()}, usable, flush=True)
    print('cache done')
