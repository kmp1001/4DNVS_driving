"""Static global teacher check on validation scenes: old rule (v1) against the distance-aware rule (v2).
  python teacher_check.py scenes...    (needs cache/teacher/<s>_{global,chunk<k>}.pt, cache/teacher_v1_loco,
                                        cache/teacher_v2/<s>_global.pt, cache/teacher_v2_loco, runtime export)
Domain of chunk k = ego_domain(k) (48 x 48 x 4 m); targets: all cameras and keyframes of chunk k, STATIC pixels only;
fixed context = real evidence outside the domain. Sources:
  chunk      teacher of chunk k alone (old rule; its own input views)
  global_v1 / global_v2    one teacher of all chunks
  loco_v1 / loco_v2        teacher of all chunks EXCEPT k: chunk k's views are held out
Metrics: PSNR, SSIM, LPIPS, coverage, LiDAR AbsRel (all / front / side / rear cameras); LiDAR geometry in the domain
(share of LiDAR-map points with a teacher anchor within 0.5 m = completeness, share of anchors within 0.5 m of a point
= accuracy; share of LiDAR-map voxels that are teacher-occupied); label coverage of the current student evidence voxels;
token counts and low-confidence share."""
import argparse, json, os
from torchvision.utils import save_image
from evaluate import *

OUT = f'{S9}/results/teacher_check_v2'
CAMSET = dict(every=list(range(6)), front=[0], side=[1, 2, 3, 4], rear=[5])
SOURCES = ['chunk', 'global_v1', 'global_v2', 'loco_v1', 'loco_v2']


def files(scene, k):
    return dict(chunk=f'{CACHE}/teacher/{scene}_chunk{k}.pt', global_v1=f'{CACHE}/teacher/{scene}_global.pt', global_v2=f'{CACHE}/teacher_v2/{scene}_global.pt',
                loco_v1=f'{CACHE}/teacher_v1_loco/{scene}_loco{k}.pt', loco_v2=f'{CACHE}/teacher_v2_loco/{scene}_loco{k}.pt')


def free_at(t, idx):
    n = int(t['free_shape'].prod())
    free = torch.from_numpy(np.unpackbits(t['free'].numpy(), count=n).astype(bool)).cuda()
    r = idx - t['free_lo'].cuda()
    inside = ((r >= 0) & (r < t['free_shape'].cuda())).all(1)
    out = torch.zeros(len(idx), dtype=torch.bool, device='cuda')
    out[inside] = free[flat_key(idx[inside], t['free_lo'], t['free_shape'])]
    return out


def main(scenes, norm_path):
    norm, dec, M = load_norm(norm_path), Decoders(None), Metrics()
    os.makedirs(f'{OUT}/images', exist_ok=True)
    out = {}
    for scene in scenes:
        data = SceneData(scene, vehicles=False)
        cloud = lidar_map(data.sc)
        rows = defaultdict(lambda: defaultdict(list))
        geo = defaultdict(lambda: defaultdict(list))
        for k in data.chunks:
            lo, shape = ego_domain(data.sc, k), torch.tensor(DOMAIN)
            targets = [render_target(data, k, t, c, lo, shape, []) for t in data.sc.chunks[k] for c in range(6)]
            s = dict(lo=lo, shape=shape, objects=[], targets=[t for t in targets if int(t['mask'].sum()) >= 500], context=context_tokens(data, k, lo, shape, []))
            ctx = context_gaussians(dec, s['context'])
            current = static_evidence(data, k, lo, shape, norm)[2]['current']['idx'].long()
            a, b = lo.numpy() * VOX, (lo + shape).numpy() * VOX
            ref = torch.from_numpy(cloud[((cloud >= a) & (cloud < b)).all(1)]).cuda()
            ref_vox = torch.unique(torch.floor(ref / VOX).long(), dim=0)
            teachers = {n: torch.load(p) for n, p in files(scene, k).items()}
            scenes_ = {n: token_scene(dec, s, {x: t['static'][x].cuda() for x in ('idx', 'code', 'anchor')}, {}) for n, t in teachers.items()}
            for n, t in teachers.items():
                sup = scenes_[n][2]
                g = geometry_metrics(cloud, s, sup)
                occupied = torch.zeros(int(shape.prod()), dtype=torch.bool, device='cuda')
                if len(sup['static'][0]):
                    occupied[flat_key(sup['static'][0], lo, shape)] = True
                g['lidar_voxels_occupied'] = float(occupied[flat_key(ref_vox, lo, shape)].float().mean())
                g['current_evidence_occupied'] = float(occupied[flat_key(current, lo, shape)].float().mean())
                g['current_evidence_free'] = float((free_at(t, current) & ~occupied[flat_key(current, lo, shape)]).float().mean())
                g['tokens_in_domain'] = len(sup['static'][0])
                if 'conf' in t['static']:
                    inside = in_grid(t['static']['idx'].long(), lo, shape)
                    g['low_confidence_share'] = float((t['static']['conf'][inside] < 1).float().mean())
                for key, x in g.items():
                    geo[n][key].append(x)
            mid = data.sc.chunks[k][len(data.sc.chunks[k]) // 2]
            images = []
            for target in s['targets']:
                shown = target['t'] == mid and target['c'] in SHOW_CAMS
                for n in SOURCES:
                    img, depth, alpha, veh = render_method(dec, s, scenes_[n][0], {}, ctx, target)
                    m = image_metrics(M, s, target, dict(all=target['mask']), img, depth, alpha, veh)
                    for group, cams in CAMSET.items():
                        if target['c'] in cams and 'all' in m:
                            rows[n][group].append(m['all'])
                    if shown:
                        images.append(torch.where(target['mask'][None], img, img * 0.35))
                if shown:
                    images.append(target['image'])
            if images:
                save_image(torch.stack(images), f'{OUT}/images/{scene}_c{k}.png', nrow=len(SOURCES) + 1)
            print(scene, k, flush=True)
        build = {n: torch.load(files(scene, 0)[n])['static_stats'] for n in ['global_v1', 'global_v2']}
        out[scene] = dict(render={n: {g: {key: float(np.mean([x[key] for x in v if key in x])) for key in ['psnr', 'ssim', 'lpips', 'coverage', 'absrel']} | dict(targets=len(v))
                                      for g, v in rows[n].items()} for n in SOURCES},
                          geometry={n: {key: float(np.mean(v)) for key, v in geo[n].items()} for n in SOURCES}, build=build)
        os.makedirs(OUT, exist_ok=True)
        json.dump(out, open(f'{OUT}/teacher_check.json', 'w'), indent=1)
    lines = ['| scene | source | PSNR | SSIM | LPIPS | coverage | AbsRel | front LPIPS | side LPIPS | rear LPIPS | LiDAR complete | accurate | LiDAR vox occupied | evidence vox occupied / free |', '|' + '---|' * 14]
    for scene, r in out.items():
        for n in SOURCES:
            x, g = r['render'][n], r['geometry'][n]
            lines.append(f"| {scene} | {n} | {x['every']['psnr']:.2f} | {x['every']['ssim']:.3f} | {x['every']['lpips']:.3f} | {x['every']['coverage']:.3f} | {x['every']['absrel']:.3f} | "
                         + ' | '.join(f"{x[c]['lpips']:.3f}" if c in x else '-' for c in ['front', 'side', 'rear'])
                         + f" | {g['completeness']:.3f} | {g['accuracy']:.3f} | {g['lidar_voxels_occupied']:.3f} | {g['current_evidence_occupied']:.3f} / {g['current_evidence_free']:.3f} |")
    open(f'{OUT}/tables.md', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--norm', default=f'{CACHE}/norm_dev.pt')
    A = ap.parse_args()
    assert all(SPLIT_OF[s] in ('train', 'val') for s in A.scenes)
    main(A.scenes, A.norm)
