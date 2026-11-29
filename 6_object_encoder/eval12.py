"""Final evaluation of the Object Encoder adaptation on the 12 evaluation vehicles: the Object-Decoder evaluation
(same vehicles, chunks, views, targets, protocol) plus OE / OEx = trained Object Encoder + Decoder (lowest validation
LPIPS) without / with history, and the background alpha (mean alpha on the supervision background mask) per variant.
usage: eval12.py SHARD N"""
import copy
from concurrent.futures import ThreadPoolExecutor
import sys
sys.path.insert(0, '/fs/gamma-projects/FFD3D/dggt_scene_20261127/objdec/scripts')
from common import *
sys.path.append(f'{B_}/dynamic_check/round2/scripts')
from dyn2 import *                       # source_views, g0_entries, render_stats, references, lidar_depth_comp, hist, ...
from objenc import OE, load_object_model, tokens_of, view_pack

OUT_ = f'{OE}/results/eval'
SHOWN_ = ['D0', 'D2_16', 'D3_16', 'OD', 'OE', 'D3x_16', 'ODx', 'OEx']
N_PIX = 50


def n_eff(g, w2c, K, m, rng):
    _, alpha, meta = rasterization(means=g[0], quats=g[4], scales=g[3], opacities=g[2], colors=g[1], viewmats=w2c[None], Ks=K[None],
                                   width=W_, height=H_, render_mode='RGB+ED')
    op, m2, con = meta['opacities'], meta['means2d'], meta['conics']
    off, ids, tw = meta['isect_offsets'].flatten(), meta['flatten_ids'], meta['tile_width']
    yx = m.nonzero()
    out, check = [], 0.0
    for i in rng.choice(len(yx), min(N_PIX, len(yx)), replace=False):
        y, x = int(yx[i, 0]), int(yx[i, 1])
        t = (y // 16) * tw + x // 16
        j = ids[int(off[t]):int(off[t + 1]) if t + 1 < len(off) else len(ids)].long()
        dx, dy = x + 0.5 - m2[j, 0], y + 0.5 - m2[j, 1]
        s = 0.5 * (con[j, 0] * dx * dx + con[j, 2] * dy * dy) + con[j, 1] * dx * dy
        al = (op[j] * torch.exp(-s)).clamp(max=0.999)
        al = al[(s >= 0) & (al >= 1 / 255)].double()
        after = torch.cumprod(1 - al, 0)
        k = int((after > 1e-4).sum())
        w = al[:k] * torch.cat([after.new_ones(1), after[:-1]])[:k]
        check = max(check, abs(float(w.sum()) - float(alpha[0, y, x, 0])))
        if len(w):
            out.append(float(w.sum() ** 2 / (w * w).sum()))
    return out, check


def static_scene(sc, i, k, g0, codec, cache, masks):
    """frozen static representation of chunk k without vehicle i, in the origin frame."""
    groups = {}
    for name in ['front', 'back']:
        G = cache[name]
        static = unpack(G['static'], len(G['views'])).clone()
        for j, (t, c) in enumerate(G['views']):
            m = masks(t, c).get(i)
            box = box_at(sc.meta['boxes'], i, sc.time(t, c))
            if m is None or box is None or not m.any():
                continue
            R, co = R_t(box, sc.origin)
            w2c, K = real_cam(sc, t, c, sc.origin)
            c2w = torch.linalg.inv(w2c.double()).float()
            vv, uu = m.nonzero(as_tuple=True)
            z = (G['depth'][j].cuda() * G['view_scale'][j].item())[vv, uu]
            X = torch.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]
            own = torch.zeros(H_, W_, dtype=torch.bool, device='cuda')
            keep = inside_box((X - co) @ R, box)
            own[vv[keep], uu[keep]] = True
            static[j] &= ~own.cpu()
        groups[name] = dict(G, static=torch.from_numpy(np.packbits(static.numpy())))
    d = build(sc, k, '6view', (cache['dino'], groups))
    z, anchor = g0.encode(d, None)
    g = g0.decode(codec(z), anchor)[0]
    S = torch.from_numpy(sc.w2s)
    s2o_R = S[:3, :3].T.float().cuda()
    s2o_t = (-S[:3, :3].T @ S[:3, 3] - torch.from_numpy(sc.origin)).float().cuda()
    return place(g, s2o_R, s2o_t)


@torch.no_grad()
def run(sc, v, g0, codec, decoder, mu, V, M, dggt_all, caches, lidar, pano, pool, oe):
    i = v['inst']
    ref = references(sc, i, pano)
    tree = cKDTree(ref)
    res = dict(v, rows=[], geometry=[], gauss_hist=[], render_hist=[], neff=[], joint=[], alpha_check=0.0)
    cm = {}

    def masks(t, c):
        if (t, c) not in cm:
            cm[(t, c)] = vehicle_mask(sc, t, c)
        return cm[(t, c)]
    for mode in ['mono', 'multi']:
        src = {k: source_views(sc, i, k, mode, caches[k], dggt_all[k], lidar) for k in v['chunks']}
        orbit_sets = None
        for k in v['chunks']:
            cur = src[k][0]
            if not cur:
                continue
            key = dict(mode=mode, chunk=k)
            hist_e = [e for j in sorted(sc.chunks) if k - 2 <= j < k for e in entries_of(sc, i, j, mode, caches[j], masks) if ann_ok(sc, e['t'], i)]
            sets = {}
            for name, entries in [('s4', g0_entries(cur, 's4')), ('s1', g0_entries(cur, 's1'))] + ([('x', g0_entries(cur, 's1') + hist_e)] if hist_e else []):
                d, p = g0_input(entries)
                if d is None:
                    continue
                z, anchor = g0.encode(d, None)
                code = (z - mu) @ V
                zh = mu + code @ V.T
                if name == 's4':
                    sets['D2_16'] = g0.decode(zh, anchor)[0]
                else:
                    sets['D3_16' if name == 's1' else 'D3x_16'] = g0.decode(zh, anchor)[0]
                    sets['OD' if name == 's1' else 'ODx'] = vehicle_gaussians(decoder, zh, anchor)
                    views = [view_pack(e, e['attn'], e['dino']) for e in entries]
                    vid, an, nb = tokens_of(views)
                    sets['OE' if name == 's1' else 'OEx'] = oe.gaussians(oe.code(oe.encode(views, vid, an, nb)), an)
            if 'D2_16' not in sets:
                continue
            sets = {'D0': [torch.cat([e['d0'][a] for e in cur]) for a in range(5)]} | sets
            box_ref = box_at(sc.meta['boxes'], i, sc.time(sc.chunks[k][len(sc.chunks[k]) // 2], 0)) or box_at(sc.meta['boxes'], i, sc.time(cur[0]['t'], cur[0]['c']))
            for name, g in sets.items():
                res['geometry'].append(dict(**key, variant=name, gaussians=len(g[0]), gaussians_opa005=int((g[2] > 0.05).sum()), **geometry(g, ref, tree, box_ref)))
                res['gauss_hist'].append(dict(**key, variant=name, **{n: hist(n, x).cpu().tolist() for n, x in gauss_values(g).items()}))
            bg_sets = []
            for grp in ['front', 'back']:
                D = dggt_all[k][grp]
                bg = D['bg'].clone()
                for j, (t, c) in enumerate(D['views']):
                    m = masks(t, c).get(i)
                    if m is not None:
                        bg[0, j] &= ~m.cpu()
                St = static_set(None, D['pm'].cuda(), D['gs'].cuda(), D['dy'].cuda(), D['conf'].cuda(), bg.cuda(), D['ts'].cuda())
                bg_sets.append([St['means'], St['rgb'], St['opa'], St['scl'], St['rot']])
            bg_g = [torch.cat([a[n] for a in bg_sets]) for n in range(5)]
            static_g = static_scene(sc, i, k, g0, codec, caches[k], masks)
            kfs = sc.chunks[k]
            used = {(e['t'], e['c']) for e in cur}
            targets = [('input_kf', t, c, t) for t, c in sorted(used)]
            targets += [('heldtime', 500 + t, c, t) for t in kfs[:-1] if t in sc.meta['sweeps'] for c in CAMS[mode]]
            if mode == 'mono':
                targets += [('heldcam', t, c, t) for t in kfs for c in range(1, 6)]
            hists, panel = {}, None
            rng = np.random.default_rng([int(sc.name[4:]), k])
            for kind, t, c, kf in targets:
                m = masks(t, c).get(i)
                box = box_at(sc.meta['boxes'], i, sc.time(t, c))
                if m is None or box is None or int(m.sum()) < MIN_PX or not ann_ok(sc, kf, i):
                    continue
                R, co = R_t(box, sc.origin)
                w2c, K = real_cam(sc, t, c, sc.origin)
                gt = sc.image(t, c).cuda()
                back = render(bg_g, w2c[None], K[None], H_, W_)[0][0]
                lids = dict(zip(['raw', 'comp'], lidar(t, c))) if t < 500 else {}
                row = dict(**key, kind=kind, t=t, c=c, has_history=bool(hist_e))
                bg_sup = supervision_masks(sc, i, t, c, m)[1]
                out = {'BG': (back.clamp(0, 1), None, torch.zeros(H_, W_, device='cuda'), {})}
                joint = {'static': render(static_g, w2c[None], K[None], H_, W_)[0][0].clamp(0, 1)}
                for name, g in sets.items():
                    gp = place(g, R, co)
                    img, depth, alpha, w, radius, ids = render_stats(gp, w2c, K, m)
                    comp = (img + (1 - alpha) * back).clamp(0, 1)
                    val = gauss_values(g)
                    wr, wsum = w[ids], float(w.sum())
                    st = dict(alpha_mean=float(alpha[m].mean()), contribution=wsum)
                    if wsum > 0:
                        wmean = lambda x, ww: float((x.double() * ww).sum() / ww.sum())
                        st.update(opacity_w=wmean(val['opacity'], w), scale_max_w=float(np.exp(wmean(val['scale_max'].clamp(min=1e-9).log(), w))),
                                  radius_px_w=float(np.exp(wmean(radius.log(), wr))))
                    h = hists.setdefault((name, kind), {})
                    for n, x in val.items():
                        h[f'{n}_w'] = h.get(f'{n}_w', 0) + hist(n, x, w)
                    h['radius_px_w'] = h.get('radius_px_w', 0) + hist('radius_px', radius, wr)
                    ne, chk = n_eff(gp, w2c, K, m, rng)
                    res['alpha_check'] = max(res['alpha_check'], chk)
                    if ne:
                        st['n_eff'] = float(np.mean(ne))
                    out[name] = (comp, depth, alpha, st)
                    # joint occlusion with the static scene
                    both = [torch.cat([static_g[a], gp[a]]) for a in range(5)]
                    joint[name] = render(both, w2c[None], K[None], H_, W_)[0][0].clamp(0, 1)
                    flag = torch.cat([torch.zeros_like(static_g[1]), torch.ones_like(gp[1])])
                    f_img, _, f_alpha = render([both[0], flag, both[2], both[3], both[4]], w2c[None], K[None], H_, W_)
                    st['obj_share'] = float(((f_img[0][0] / f_alpha[0].clamp(min=1e-6) >= 0.5) & (f_alpha[0] > 0.01))[m].float().mean())
                names = list(out)
                shown = [torch.where(m[None], out[n][0], gt).clamp(0, 1) for n in names] + [torch.where(m[None], x, gt) for x in joint.values()]
                gt_np = gt.permute(1, 2, 0).cpu().numpy()
                ssim = list(pool.map(lambda x: structural_similarity(x, gt_np, channel_axis=2, data_range=1.0, full=True)[1].mean(-1),
                                     [x.permute(1, 2, 0).cpu().numpy() for x in shown]))
                common = torch.stack([out[n][2] >= 0.5 for n in ['D0', 'D2_16', 'D3_16', 'OD', 'OE'] if n in out]).all(0)
                for n, (name, img, sm) in enumerate(zip(names + list(joint), shown, ssim)):
                    lm = M.lp_map(img[None] * 2 - 1, gt[None] * 2 - 1)[0, 0]
                    r = dict(px=int(m.sum()), psnr=float(-10 * torch.log10(((img - gt) ** 2).mean(0)[m].mean() + 1e-12)),
                             ssim=float(torch.from_numpy(sm).cuda()[m].mean()), lpips=float(lm[m].mean()))
                    if n >= len(names):
                        res['joint'].append(dict(**row, variant=name, **r, obj_share=out[name][3]['obj_share'] if name in out else None))
                        continue
                    _, depth, alpha, st = out[name]
                    sil = alpha >= 0.5
                    r.update(coverage=float(sil[m].float().mean()), iou=float((sil & m).sum() / (sil | m).sum().clamp(min=1)))
                    if name != 'BG' and bg_sup.any():
                        r['bg_alpha'] = float(alpha[bg_sup].mean())
                    if name != 'BG':
                        for tag, lid in lids.items():
                            for mname, extra in [('absrel', sil), ('absrel_common', common)]:
                                dm = m & extra & (lid > 0) & (lid < 80)
                                if int(dm.sum()) >= 5:
                                    r[f'{mname}_{tag}'] = float(((depth[dm] - lid[dm]).abs() / lid[dm]).mean())
                    res['rows'].append(dict(**row, variant=name, **r, **st))
                if kind == 'input_kf' and (panel is None or int(m.sum()) > panel[0]):
                    panel = (int(m.sum()), t, c, m, gt, {n: o[0] for n, o in out.items()}, joint)
            res['render_hist'] += [dict(**key, variant=n, kind=kind, **{a: b.cpu().tolist() for a, b in h.items()}) for (n, kind), h in hists.items()]
            if orbit_sets is None or hist_e:
                orbit_sets = (k, sets, box_ref, max(cur, key=lambda e: len(e['s4']['z'])), panel)
        if orbit_sets:
            figures(sc, v, mode, *orbit_sets)
    return res


def figures(sc, v, mode, k, sets, box, e, panel):
    i = v['inst']
    az = [0, 45, 90, 180, 270]
    W, H = 260, 147
    canvas = Image.new('RGB', (90 + len(az) * W, 18 + len(SHOWN_) * H + 200), 'white')
    dr = ImageDraw.Draw(canvas)
    dr.text((4, 4), f"{v['scene']} {i[:8]} {v['category']} {v['motion']} {mode} chunk {k}; azimuth about the object x (front) axis: {az}", fill='black')
    for row, name in enumerate(SHOWN_):
        dr.text((4, 18 + row * H + H // 2), name if name in sets else f'{name} n/a', fill='black')
        for col, a in enumerate(az):
            if name in sets:
                canvas.paste(to_pil(orbit(sets[name], box, a)).resize((W, H)), (90 + col * W, 18 + row * H))
    gt = to_pil(sc.image(e['t'], e['c']))
    m = vehicle_mask(sc, e['t'], e['c'])[i].nonzero()
    y0, x0 = m.min(0).values.tolist(); y1, x1 = m.max(0).values.tolist()
    crop = gt.crop((max(0, x0 - 10), max(0, y0 - 10), min(W_, x1 + 10), min(H_, y1 + 10)))
    s = min(400 / crop.width, 190 / crop.height)
    canvas.paste(crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s)))), (90, 18 + len(SHOWN_) * H + 5))
    canvas.save(f'{OUT_}/images/{i[:8]}_{mode}.png')
    if panel is None:
        return
    _, t, c, mask, gt, comps, joint = panel
    yx = mask.nonzero()
    y0, x0 = yx.min(0).values.tolist(); y1, x1 = yx.max(0).values.tolist()
    area = (max(0, x0 - 40), max(0, y0 - 30), min(W_, x1 + 40), min(H_, y1 + 30))
    cols = ['image', 'BG'] + [n for n in SHOWN_ if n in comps]
    rows = [('object in front over DGGT background', [gt if n == 'image' else comps[n] for n in cols]),
            ('joint rendering with the static GSF', [gt if n == 'image' else joint['static'] if n == 'BG' else joint[n] for n in cols])]
    first = to_pil(gt).crop(area)
    s = min(300 / first.width, 220 / first.height)
    w, h = int(first.width * s), int(first.height * s)
    canvas = Image.new('RGB', (len(cols) * (w + 6), 2 * (h + 32) + 18), 'white')
    dr = ImageDraw.Draw(canvas)
    dr.text((4, 4), f"{v['scene']} {i[:8]} {mode} input keyframe t={t} cam={c}", fill='black')
    for r, (title, ims) in enumerate(rows):
        dr.text((4, 18 + r * (h + 32)), title + '   columns: ' + ' | '.join('static only' if r and n == 'BG' else n for n in cols), fill='black')
        for n, x in enumerate(ims):
            canvas.paste(to_pil(x).crop(area).resize((w, h), Image.NEAREST), (n * (w + 6), 18 + r * (h + 32) + 14))
    canvas.save(f'{OUT_}/images/{i[:8]}_{mode}_target.png')


if __name__ == '__main__':
    t0 = time.time()
    os.makedirs(f'{OUT_}/images', exist_ok=True)
    scenes = {n: Scene6(n) for n in sorted({m['scene'] for m in manifests(ROOT, 'val')})}
    shard, n_shards = int(sys.argv[1]), int(sys.argv[2])
    chosen = json.load(open(f'{B_}/dynamic_check/results/selection.json'))['chosen'][shard::n_shards]
    model, M = load_model('waymo'), Metrics()
    g0 = load_g0()
    pca = torch.load(PCA)
    codec = Codec(pca, 16, pca_only=True).cuda()
    mu, V = pca['mu'].float().cuda(), pca['V'][:, :16].float().cuda()
    decoder = copy.deepcopy(g0.fine.dec)
    decoder.load_state_dict(torch.load(f'{OD}/results/train/decoder.pt'))
    pool = ThreadPoolExecutor(2)
    oe = load_object_model(f'{OE}/results/train/best.pt').eval()
    for name in sorted({c['scene'] for c in chosen}):
        todo = [c for c in chosen if c['scene'] == name and not os.path.exists(f"{OUT_}/{c['inst'][:8]}.json")]
        if not todo:
            continue
        sc = scenes[name]
        pano = dict(np.load(f'{sc.dir}/panoptic_veh.npz'))
        depth_cache = {}

        def lidar(t, c):
            if (t, c) not in depth_cache:
                depth_cache[(t, c)] = (sc.lidar_depth(t, c).cuda(), lidar_depth_comp(sc, pano, t, c)[0].cuda())
            return depth_cache[(t, c)]
        need = sorted({k for c in todo for k in c['chunks']})
        every = sorted({j for k in need for j in sc.chunks if k - 2 <= j <= k})
        caches, dggt_all = {}, {}
        for k in every:
            d = f'{ROOT}/{name}/c{k}'
            caches[k] = {g: torch.load(f'{d}/{g}.pt') for g in ['mono', 'front', 'back']} | dict(dino=torch.load(f'{d}/dino.pt'))
        for k in need:
            dggt_all[k] = dggt_chunk(model, sc, k, caches[k])[0]
            print(name, k, 'DGGT done', f'{time.time() - t0:.0f}s', flush=True)
        for c in todo:
            res = run(sc, c, g0, codec, decoder, mu, V, M, dggt_all, caches, lidar, pano, pool, oe)
            tmp = f"{OUT_}/{c['inst'][:8]}.tmp"
            json.dump(res, open(tmp, 'w')); os.replace(tmp, f"{OUT_}/{c['inst'][:8]}.json")
            print(name, c['inst'][:8], 'rows', len(res['rows']), 'alpha check', res['alpha_check'], f'{time.time() - t0:.0f}s', flush=True)
    print(f'eval done {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
