"""Zero-shot check of the static-trained G0 (R3), its Gaussian decoder and PCA-16 on tracked vehicles (nothing trained).
ORACLE inputs: nuScenes 3D box trajectories and instance ids. Validation scenes only (test stays isolated).
usage: dyn_check.py   -> results/selection.json, results/<instance>.json, results/images/<instance>_<mode>.png

Ownership of a pixel by vehicle i in a view: projected box (nearer box wins) AND SegFormer vehicle class (s3t2_dyn.
vehicle_mask) AND the 3D point (cached DGGT depth x S1 view scale, real camera) inside the box at the exposure time
enlarged by 0.5 m. Source views: the 8 keyframes of a chunk, mono = CAM_FRONT (mono encoding group), multi = all six
cameras (front + back groups); a view is used if >= 20 stride-4 points are owned.
Variants (same source views for V0-V2):
  V0  released DGGT Gaussians of every owned pixel (full resolution, raw opacity), moved to object-local coordinates
  V1  G0 on the owned stride-4 points in object-local coordinates (box frame, x = length axis, z up; view direction
      rotated, depth = observed camera depth), 0.25 m voxels, 128-d latent
  V2  V1 latent -> PCA-16 -> G0 Gaussian decoder
  V3  as V2 with the owned points of this chunk AND of all earlier selected chunks of the vehicle, aggregated before
      encoding (extra input: history only; never later chunks)
Target time: object-local Gaussians -> box at the target exposure time (centres and orientations).
Composite = object over one background image shared by all variants (released DGGT static Gaussians of the target chunk
without this vehicle's source pixels), object always in front: img = C_obj + (1 - alpha_obj) B. Mask = the target
vehicle mask (visible pixels). Targets (mask >= 400 px, annotation visibility >= 3 and >= 10 LiDAR points): input_kf
(source camera keyframes), heldtime (mid-interval sweeps, source cameras), heldcam (mono only: other cameras, keyframes).
Geometry in the object frame against the vehicle's LiDAR points (panoptic) aggregated over all its keyframes."""
import json, os, sys, time
B_ = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'
sys.path[:0] = [f'{B_}/stage8/scripts', f'{B_}/stage6/scripts']
from codec import *
from geometry import encode_group
from s3t2_dyn import vehicle_mask, R_t
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

ROOT = '/scratch1/jlin1219/dggt_s6_cache_s1'
OUT = f'{B_}/dynamic_check/results'
MARGIN, MIN_PTS, MIN_PX, MAX_CHUNKS = 0.5, 20, 400, 3
QUOTA = dict(stationary=4, same_direction=3, turning=2, oncoming=2, crossing=1)
CAMS = dict(mono=[0], multi=[0, 1, 2, 3, 4, 5])
GROUPS = dict(mono=['mono'], multi=['front', 'back'])
VARIANTS = ['V0', 'V1', 'V2', 'V3']


def ann_ok(sc, t, i):
    a = {b['inst']: b for b in sc.meta['boxes'][t]['boxes']}.get(i)
    return a is not None and a['visibility'] >= 3 and a['n_lidar'] >= 10


def select(scenes):
    """about 12 vehicles from annotations and masks only (no reconstruction result involved)."""
    cands = []
    for name, sc in scenes.items():
        obs = {}
        for k, kfs in sc.chunks.items():
            for t in kfs:
                for c in range(6):
                    for i, m in vehicle_mask(sc, t, c).items():
                        px = int(m.sum())
                        if px >= MIN_PX and ann_ok(sc, t, i):
                            obs.setdefault(i, {}).setdefault(k, []).append((t, c, px))
        for i, by in obs.items():
            valid = sorted(k for k, v in by.items() if len({o[0] for o in v}) >= 3)
            if len(valid) < 2:
                continue
            ts = sorted({o[0] for k in valid for o in by[k]})
            boxes = [box_at(sc.meta['boxes'], i, sc.time(t, 0)) for t in ts]
            ts, boxes = zip(*[(t, b) for t, b in zip(ts, boxes) if b is not None])
            C = np.array([b['center'] for b in boxes])
            yaw = np.unwrap([np.arctan2(*quat_R(b['quat'])[[1, 0], 0]) for b in boxes])
            fwd = np.mean([sc.c2w[t, 0][:2, 2] for t in ts], axis=0); fwd /= np.linalg.norm(fwd)
            vel = C[-1, :2] - C[0, :2]
            cos = float(vel @ fwd / max(np.linalg.norm(vel), 1e-6))
            if not sc.meta['instances'][i]['moving']:
                motion = 'stationary'
            elif np.degrees(yaw.max() - yaw.min()) >= 30:
                motion = 'turning'
            else:
                motion = 'same_direction' if cos > 0.707 else 'oncoming' if cos < -0.707 else 'crossing'
            dist = float(np.median([np.linalg.norm(np.array(b['center'])[:2] - sc.c2w[t, 0][:2, 3]) for t, b in zip(ts, boxes)]))
            cands.append(dict(inst=i, scene=name, category=sc.meta['instances'][i]['category'], motion=motion, distance=dist,
                              bin='near' if dist < 15 else 'mid' if dist < 30 else 'far', yaw_range_deg=float(np.degrees(yaw.max() - yaw.min())),
                              travel_m=float(np.linalg.norm(vel)), chunks=valid[:MAX_CHUNKS], valid_chunks=valid,
                              front=sum(any(o[1] == 0 for o in by[k]) for k in valid[:MAX_CHUNKS]),
                              score=int(sum(min(sum(o[2] for o in by[k]), 50000) for k in valid[:MAX_CHUNKS]))))
    chosen = []

    def take(pool, n):
        for _ in range(n):
            rest = [c for c in pool if c not in chosen]
            if not rest:
                return
            have = lambda key, v: sum(x[key] == v for x in chosen)
            chosen.append(max(rest, key=lambda c: (have('category', c['category']) == 0, -have('bin', c['bin']), -have('scene', c['scene']),
                                                   c['front'] > 0, len(c['chunks']), c['score'])))
    for motion, n in QUOTA.items():
        take([c for c in cands if c['motion'] == motion], n)
    take(cands, 12 - len(chosen))
    return chosen, cands


def dggt_chunk(model, sc, k, cache):
    """released DGGT outputs of the three encoding groups of a chunk, geometry with the cached S1 scale (on the CPU)."""
    out, diff = {}, 0.0
    for g in ['mono', 'front', 'back']:
        P = encode_group(model, sc, sc.chunks[k], GROUP_CAMS[g])[0]
        assert [tuple(v) for v in P['views']] == [tuple(v) for v in cache[g]['views']]
        diff = max(diff, float((P['depth'].cpu() - cache[g]['depth']).abs().median() / cache[g]['depth'].median()))
        pm, gs = real_geometry(P, sc, cache[g]['view_scale'].numpy(), sc.origin)
        out[g] = dict(views=[tuple(v) for v in P['views']], pm=pm.cpu(), gs=gs.cpu(), dy=P['dy'].cpu(), conf=P['gs_conf'].cpu(), bg=P['bg'].cpu(),
                      ts=P['timestamps'].cpu())
        del P, pm, gs
        torch.cuda.empty_cache()
    return out, diff


def inside_box(local, box):
    w, l, h = box['size']
    half = torch.tensor([l / 2, w / 2, h / 2], device='cuda') + MARGIN
    return (local.abs() <= half).all(1)


def source_views(sc, i, k, mode, cache, dggt):
    """per usable source view: the owned stride-4 points (object frame) and the released DGGT Gaussians (object frame)."""
    v, u = torch.meshgrid(torch.arange(STRIDE // 2, H_, STRIDE, device='cuda'), torch.arange(STRIDE // 2, W_, STRIDE, device='cuda'), indexing='ij')
    v, u = v.flatten(), u.flatten()
    out, px = [], dict(mask=0, owned=0)
    for g in GROUPS[mode]:
        G = cache[g]
        for j, (t, c) in enumerate(G['views']):
            m = vehicle_mask(sc, t, c).get(i)
            box = box_at(sc.meta['boxes'], i, sc.time(t, c))
            if m is None or box is None or not m.any():
                continue
            R, co = R_t(box, sc.origin)
            w2c, K = real_cam(sc, t, c, sc.origin)
            c2w = torch.linalg.inv(w2c.double()).float()
            z_all = G['depth'][j].cuda() * G['view_scale'][j].item()
            vv, uu = v[m[v, u]], u[m[v, u]]
            z = z_all[vv, uu]
            X = torch.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]
            local = (X - co) @ R
            keep = inside_box(local, box)
            px['mask'] += len(keep); px['owned'] += int(keep.sum())
            if int(keep.sum()) < MIN_PTS:
                continue
            vv, uu, z, X, local = vv[keep], uu[keep], z[keep], X[keep], local[keep]
            e = dict(chunk=k, t=t, c=c, local=local, z=z, dir=F.normalize(X - c2w[:3, 3], dim=1) @ R, vv=vv, uu=uu,
                     dino=cache['dino'][sc.chunks[k].index(t), c], attn=G['attn'][j])
            D = dggt[g]
            pm = D['pm'][0, j].cuda()
            full = m & inside_box(((pm - co) @ R).reshape(-1, 3), box).reshape(H_, W_)
            rgb, opa, scl, rot = get_split_gs(D['gs'][:, j].cuda(), full[None])
            e['v0'] = [(pm[full] - co) @ R, rgb, opa, scl, quat_mul(mat_to_quat(R.T.double()), rot)]
            out.append(e)
    return out, px


@torch.no_grad()
def g0_input(entries):
    """the d dict of model.build for owned object points of the given source views (object frame)."""
    acc = {n: [] for n in ['X', 'z', 'dir', 'pid', 'off', 'grid', 'slot']}
    for s, e in enumerate(entries):
        vv, uu = e['vv'], e['uu']
        acc['X'].append(e['local']); acc['z'].append(e['z']); acc['dir'].append(e['dir'])
        acc['pid'].append((vv // 14) * GW + uu // 14 + s * GH * GW)
        acc['off'].append(torch.stack([(uu % 14 + 0.5) / 14, (vv % 14 + 0.5) / 14], 1))
        acc['grid'].append(torch.stack([(uu + 0.5) / W_ * 2 - 1, (vv + 0.5) / H_ * 2 - 1], 1))
        acc['slot'].append(torch.full((len(vv),), s, device='cuda'))
    p = {n: torch.cat(a) for n, a in acc.items()}
    _, vid = torch.unique(torch.floor(p['X'] / VOXEL).long(), dim=0, return_inverse=True)
    n = int(vid.max()) + 1
    if n < K_NB:                                   # G0 attends to 16 neighbouring tokens
        return None, p
    cnt = torch.bincount(vid, minlength=n).float()
    anchor = torch.zeros(n, 3, device='cuda').index_add_(0, vid, p['X']) / cnt[:, None]
    geo = torch.cat([(p['X'] - anchor[vid]) / VOXEL, p['dir'], p['z'].clamp(min=1e-3).log()[:, None]], 1)
    d = dict(dino=torch.stack([e['dino'] for e in entries]).cuda().float().reshape(-1, 1024),
             maps=[e['attn'].cuda().float().T.reshape(2048, GH, GW) for e in entries], pid=p['pid'], off=p['off'], grid=p['grid'].float(),
             counts=[len(e['vv']) for e in entries], geo=geo, vid=vid, cnt=cnt, anchor=anchor)
    dist, nb = knn(anchor, anchor, K_NB, chunk=1000)
    valid = dist <= RADIUS
    rel = (anchor[nb] - anchor[:, None]) / RADIUS
    d.update(nb=nb, valid=valid, rel=torch.cat([rel, (dist / RADIUS)[..., None]], -1) * valid[..., None])
    return d, p


def place(g, R, co):
    """object-frame Gaussians [means, rgb, opa, scales, quat] -> origin frame at a box pose."""
    return [g[0] @ R.T + co, g[1], g[2], g[3], quat_mul(mat_to_quat(R.double()), g[4])]


def lidar_reference(sc, i):
    pano = np.load(f'{sc.dir}/panoptic_veh.npz')
    out = []
    for t in range(sc.meta['n_keyframes']):
        box = box_at(sc.meta['boxes'], i, sc.time(t, 0))
        if box is None:
            continue
        pts = pano[str(t)] + sc.origin
        pts = pts[inside(pts, box, 0.1)]
        if len(pts):
            out.append((pts - np.array(box['center'])) @ quat_R(box['quat']))
    return np.concatenate(out)


def geometry(g, ref, tree, box):
    x = g[0][g[2] > 0.05].cpu().numpy()
    if len(x) == 0:
        return dict(n=0)
    d_acc = tree.query(x)[0]
    d_com = cKDTree(x).query(ref)[0]
    w, l, h = box['size']
    return dict(n=len(x), acc_02=float((d_acc < 0.2).mean()), acc_05=float((d_acc < 0.5).mean()), comp_02=float((d_com < 0.2).mean()),
                comp_05=float((d_com < 0.5).mean()), in_box_02=float((np.abs(x) <= np.array([l, w, h]) / 2 + 0.2).all(1).mean()),
                voxels_025=int(len(np.unique(np.floor(x / 0.25), axis=0))), median_dist=float(np.median(d_acc)))


def orbit(g, box, az, el=10.0):
    w, l, h = box['size']
    d = 1.8 * l + 2.0
    a, e = np.radians(az), np.radians(el)
    eye = np.array([d * np.cos(a) * np.cos(e), d * np.sin(a) * np.cos(e), d * np.sin(e)])
    fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, np.cross(fwd, right), fwd, eye
    w2c = torch.from_numpy(np.linalg.inv(c2w)).float().cuda()
    K = torch.tensor([[450., 0, 259], [0, 450, 147], [0, 0, 1]], device='cuda')
    return render(g, w2c[None], K[None], H_, W_)[0][0].clamp(0, 1)


def to_pil(x):
    return Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))


@torch.no_grad()
def run_vehicle(sc, v, g0, codec, var, M, dggt_all, caches):
    i = v['inst']
    ref = lidar_reference(sc, i)
    tree = cKDTree(ref)
    res = dict(v, lidar_ref_points=len(ref), rows=[], geometry=[], latent=[], history=[], ownership=[])
    for mode in ['mono', 'multi']:
        src = {k: source_views(sc, i, k, mode, caches[k], dggt_all[k]) for k in v['chunks']}
        orbit_sets = None
        for n_k, k in enumerate(v['chunks']):
            cur, px = src[k]
            res['ownership'].append(dict(mode=mode, chunk=k, views=len(cur), mask_points=px['mask'], owned_points=px['owned']))
            if not cur:
                continue
            hist = [e for j in v['chunks'][:n_k] for e in src[j][0]]
            sets, lat = {}, {}
            sets['V0'] = [torch.cat([e['v0'][a] for e in cur]) for a in range(5)]
            for name, entries in [('cur', cur)] + ([('hist', cur + hist)] if hist else []):
                d, p = g0_input(entries)
                if d is None:
                    res['too_few_tokens'] = res.get('too_few_tokens', []) + [dict(mode=mode, chunk=k, input=name)]
                    continue
                z, anchor = g0.encode(d, None)
                zh = codec(z)
                lat[name] = dict(tokens=len(z), mse_over_var=float(((zh - z) ** 2).mean()) / var)
                if name == 'cur':
                    sets['V1'] = g0.decode(z, anchor)[0]
                    sets['V2'] = g0.decode(zh, anchor)[0]
                else:
                    sets['V3'] = g0.decode(zh, anchor)[0]
                    has_cur = torch.zeros(len(z), device='cuda').index_add_(0, d['vid'], (p['slot'] < len(cur)).float()) > 0
                    flag = has_cur.repeat_interleave(len(sets['V3'][0]) // len(z))
                    h = dict(mode=mode, chunk=k, tokens=len(z), history_only_tokens=int((~has_cur).sum()))
                    for part, sel in [('current_voxels', flag), ('history_only_voxels', ~flag)]:
                        x = sets['V3'][0][sel & (sets['V3'][2] > 0.05)].cpu().numpy()
                        h[f'acc_05_{part}'] = float((tree.query(x)[0] < 0.5).mean()) if len(x) else None
                    for part, sel in [('current_points', p['slot'] < len(cur)), ('history_points', p['slot'] >= len(cur))]:
                        h[f'median_dist_{part}'] = float(np.median(tree.query(p['X'][sel].cpu().numpy())[0]))
                    res['history'].append(h)
            if 'V1' not in sets:
                continue
            res['latent'] += [dict(mode=mode, chunk=k, input=n, **x) for n, x in lat.items()]
            box_ref = box_at(sc.meta['boxes'], i, sc.time(sc.chunks[k][len(sc.chunks[k]) // 2], 0)) or box_at(sc.meta['boxes'], i, sc.time(cur[0]['t'], cur[0]['c']))
            for name, g in sets.items():
                res['geometry'].append(dict(mode=mode, chunk=k, variant=name, gaussians=len(g[0]), **geometry(g, ref, tree, box_ref)))
            # background shared by all variants
            bg_sets = []
            for grp in ['front', 'back']:
                D = dggt_all[k][grp]
                bg = D['bg'].clone()
                for j, (t, c) in enumerate(D['views']):
                    m = vehicle_mask(sc, t, c).get(i)
                    if m is not None:
                        bg[0, j] &= ~m.cpu()
                S = static_set(None, D['pm'].cuda(), D['gs'].cuda(), D['dy'].cuda(), D['conf'].cuda(), bg.cuda(), D['ts'].cuda())
                bg_sets.append([S['means'], S['rgb'], S['opa'], S['scl'], S['rot']])
            bg_g = [torch.cat([a[n] for a in bg_sets]) for n in range(5)]
            kfs = sc.chunks[k]
            used = {(e['t'], e['c']) for e in cur}
            targets = [('input_kf', t, c, t) for t, c in sorted(used)]
            targets += [('heldtime', 500 + t, c, t) for t in kfs[:-1] if t in sc.meta['sweeps'] for c in CAMS[mode]]
            if mode == 'mono':
                targets += [('heldcam', t, c, t) for t in kfs for c in range(1, 6)]
            for kind, t, c, kf in targets:
                m = vehicle_mask(sc, t, c).get(i)
                box = box_at(sc.meta['boxes'], i, sc.time(t, c))
                if m is None or box is None or int(m.sum()) < MIN_PX or not ann_ok(sc, kf, i):
                    continue
                R, co = R_t(box, sc.origin)
                w2c, K = real_cam(sc, t, c, sc.origin)
                gt = sc.image(t, c).cuda()
                back = render(bg_g, w2c[None], K[None], H_, W_)[0][0]
                lid = sc.lidar_depth(t, c).cuda() if t < 500 else None
                out = {}
                for name, g in sets.items():
                    img, depth, alpha = render(place(g, R, co), w2c[None], K[None], H_, W_)
                    comp = (img[0] + (1 - alpha[0]) * back).clamp(0, 1)
                    out[name] = (comp, depth[0], alpha[0])
                common = torch.stack([o[2] >= 0.5 for o in out.values()]).all(0)
                for name, (comp, depth, alpha) in out.items():
                    r = M.masked(torch.where(m[None], comp, gt), gt, dict(vehicle=m), alpha)['vehicle']
                    sil = alpha >= 0.5
                    r.update(iou=float((sil & m).sum() / (sil | m).sum().clamp(min=1)))
                    if lid is not None:
                        for tag, extra in [('absrel', sil), ('absrel_common', common)]:
                            dm = m & extra & (lid > 0) & (lid < 80)
                            if int(dm.sum()) >= 5:
                                r[tag] = float(((depth[dm] - lid[dm]).abs() / lid[dm]).mean())
                    res['rows'].append(dict(mode=mode, chunk=k, variant=name, kind=kind, t=t, c=c, has_history=bool(hist), **r))
            if orbit_sets is None or hist:
                big = max(cur, key=lambda e: len(e['vv']))
                orbit_sets = (k, sets, box_ref, big)
        if orbit_sets:
            k, sets, box, e = orbit_sets
            az = [0, 45, 90, 180, 270]
            W, H = 260, 147
            canvas = Image.new('RGB', (90 + len(az) * W, 18 + len(VARIANTS) * H + 200), 'white')
            dr = ImageDraw.Draw(canvas)
            dr.text((4, 4), f"{v['scene']} {i[:8]} {v['category']} {v['motion']} {mode} chunk {k}; azimuth about the object x (front) axis: " + str(az), fill='black')
            for row, name in enumerate(VARIANTS):
                dr.text((4, 18 + row * H + H // 2), name if name in sets else f'{name} n/a', fill='black')
                for col, a in enumerate(az):
                    if name in sets:
                        canvas.paste(to_pil(orbit(sets[name], box, a)).resize((W, H)), (90 + col * W, 18 + row * H))
            gt = to_pil(sc.image(e['t'], e['c']))
            m = vehicle_mask(sc, e['t'], e['c'])[i].nonzero()
            y0, x0 = m.min(0).values.tolist(); y1, x1 = m.max(0).values.tolist()
            crop = gt.crop((max(0, x0 - 10), max(0, y0 - 10), min(W_, x1 + 10), min(H_, y1 + 10)))
            s = min(400 / crop.width, 190 / crop.height)
            canvas.paste(crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s)))), (90, 18 + len(VARIANTS) * H + 5))
            dr.text((4, 18 + len(VARIANTS) * H + 90), 'source image', fill='black')
            canvas.save(f"{OUT}/images/{i[:8]}_{mode}.png")
    return res


if __name__ == '__main__':
    t0 = time.time()
    val = manifests(ROOT, 'val')
    scenes = {n: Scene6(n) for n in sorted({m['scene'] for m in val})}
    if os.path.exists(f'{OUT}/selection.json'):
        chosen = json.load(open(f'{OUT}/selection.json'))['chosen']
    else:
        chosen, cands = select(scenes)
        json.dump(dict(chosen=chosen, candidates=cands), open(f'{OUT}/selection.json', 'w'), indent=1)
        print(len(cands), 'candidates', flush=True)
    for c in chosen:
        print(c['scene'], c['inst'][:8], c['category'], c['motion'], round(c['distance'], 1), c['chunks'], c['front'], flush=True)
    print(f'selection {time.time() - t0:.0f}s', flush=True)
    model, M = load_model('waymo'), Metrics()
    g0 = load_g0()
    pca = torch.load(f'{B_}/stage8/results/a/pca.pt')
    codec = Codec(pca, 16, pca_only=True).cuda()
    for name in sorted({c['scene'] for c in chosen}):
        todo = [c for c in chosen if c['scene'] == name and not os.path.exists(f"{OUT}/{c['inst'][:8]}.json")]
        if not todo:
            continue
        sc = scenes[name]
        caches, dggt_all, diffs = {}, {}, {}
        for k in sorted({k for c in todo for k in c['chunks']}):
            d = f'{ROOT}/{name}/c{k}'
            caches[k] = {g: torch.load(f'{d}/{g}.pt') for g in ['mono', 'front', 'back']}
            caches[k]['dino'] = torch.load(f'{d}/dino.pt')
            dggt_all[k], diffs[k] = dggt_chunk(model, sc, k, caches[k])
            print(name, k, 'DGGT done, relative depth difference to cache', diffs[k], f'{time.time() - t0:.0f}s', flush=True)
        for c in todo:
            res = run_vehicle(sc, c, g0, codec, pca['var'], M, dggt_all, caches)
            res['depth_diff_to_cache'] = {k: diffs[k] for k in c['chunks']}
            tmp = f"{OUT}/{c['inst'][:8]}.tmp"
            json.dump(res, open(tmp, 'w')); os.replace(tmp, f"{OUT}/{c['inst'][:8]}.json")
            print(name, c['inst'][:8], 'rows', len(res['rows']), f'{time.time() - t0:.0f}s', flush=True)
    print(f'dyn check done {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
