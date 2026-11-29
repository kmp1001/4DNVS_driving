"""Task 6 quality check of the global multi-view teacher against the per-chunk multi-view teachers (validation scenes).
  python teacher_check.py scenes...     (needs cache/evidence, cache/teacher/<scene>_global.pt and _chunk<k>.pt)
Domain of chunk k = ego_domain(k); targets: all cameras and keyframes of chunk k. Compared sources:
  own       teacher of chunk k
  neighbour teacher of the adjacent chunk applied to chunk k (shows what independent chunk teachers disagree on)
  global    one teacher of all chunks
Metrics on the domain's pixels (all / front / side / rear cameras, vehicles): PSNR, SSIM, LPIPS, coverage, AbsRel.
Cross-chunk consistency on the volume: of the tokens of the UNION of all per-chunk teachers (and of the global teacher)
the share seen through by observations of any chunk (front >= 1 and front > surface), and the number of voxels where
the per-chunk teachers hold different codes (mean pairwise distance in code standard deviations).
Vehicle renders use the current Object Decoder: provisional until it is accepted."""
import argparse, json, os
from torchvision.utils import save_image
from evaluate import *

OUT = f'{S9}/results/teacher_check'
CAMSET = dict(front=[0], side=[1, 2, 3, 4], rear=[5])


@torch.no_grad()
def volume_stats(tokens, views):
    """tokens: list of static token dicts (several teachers) -> conflict share, duplicate voxels, code disagreement."""
    idx = torch.cat([t['idx'].cuda().long() for t in tokens])
    anchor = torch.cat([t['anchor'].cuda() for t in tokens])
    code = torch.cat([t['code'].cuda() for t in tokens])
    surface, front = visibility_votes(anchor, views)
    uniq, vid, count = torch.unique(idx, dim=0, return_inverse=True, return_counts=True)
    out = dict(tokens=len(idx), voxels=len(uniq), conflict_share=float(((front >= 1) & (front > surface)).float().mean()),
               seen_through_share=float((front >= 1).float().mean()), voxels_in_several_teachers=int((count > 1).sum()))
    if out['voxels_in_several_teachers']:
        sd = code.std(0)
        x = code / sd
        mean = torch.zeros(len(uniq), x.shape[1], device='cuda').index_add_(0, vid, x) / count[:, None]
        dev = (x - mean[vid]).pow(2).mean(1)
        out['code_rms_disagreement_sd'] = float(dev[count[vid] > 1].mean().sqrt())
    return out


def main(scenes, norm_path):
    norm, dec, M = load_norm(norm_path), Decoders(), Metrics()
    os.makedirs(f'{OUT}/images', exist_ok=True)
    out = {}
    for scene in scenes:
        data = SceneData(scene)
        chunks = {k: torch.load(f'{CACHE}/teacher/{scene}_chunk{k}.pt') for k in data.chunks}
        mv_views = []
        for k in data.chunks:
            G = load_chunk(scene, k, GROUPS_MV)
            mv_views += [(v['w2c'], v['K'], v['depth'], v['valid']) for v in chunk_views(data.sc, k, G, GROUPS_MV)]
        rec = dict(volume=dict(union_of_chunk_teachers=volume_stats([t['static'] for t in chunks.values()], mv_views),
                               global_teacher=volume_stats([data.teacher['static']], mv_views)),
                   build={n: json.load(open(f'{CACHE}/log/teacher_{scene}_{n}.json')) for n in ['global'] + [f'chunk{k}' for k in data.chunks]})
        rows = defaultdict(lambda: defaultdict(list))
        for k in data.chunks:
            neighbour = k + 1 if k + 1 in data.chunks else k - 1
            s = fixed_sample(data, k, norm)
            ctx = context_gaussians(dec, s['context'])
            sources = dict(own=chunks[k], neighbour=chunks.get(neighbour), global_=data.teacher)
            scenes_ = {n: token_scene(dec, s, *teacher_tokens(t))[:2] for n, t in sources.items() if t is not None}
            images = []
            mid = data.sc.chunks[k][len(data.sc.chunks[k]) // 2]
            for target in s['targets']:
                shown = target['t'] == mid and target['c'] in SHOW_CAMS
                for n, (parts, obj) in scenes_.items():
                    img, depth, alpha, veh = render_method(dec, s, parts, obj, ctx, target)
                    m = image_metrics(M, s, target, dict(all=target['mask'], vehicle=target['vehicle_mask']), img, depth, alpha, veh)
                    for group, cams in dict(CAMSET, every=list(range(6))).items():
                        if target['c'] in cams and 'all' in m:
                            rows[n][group].append(m['all'])
                    if 'vehicle' in m:
                        rows[n]['vehicle'].append(m['vehicle'])
                    if shown:
                        images.append(torch.where(target['mask'][None], img, img * 0.35))
                if shown:
                    images.append(target['image'])
            if images:
                save_image(torch.stack(images), f'{OUT}/images/{scene}_c{k}.png', nrow=len(scenes_) + 1)
        rec['render'] = {n: {g: {key: float(np.mean([x[key] for x in v if key in x])) for key in ['psnr', 'ssim', 'lpips', 'coverage', 'absrel']} | dict(targets=len(v))
                             for g, v in by.items()} for n, by in rows.items()}
        rec['tokens'] = dict(global_static=len(data.teacher['static']['idx']), chunk_static=[len(t['static']['idx']) for t in chunks.values()],
                             global_vehicles=len(data.teacher['objects']), chunk_vehicles=[len(t['objects']) for t in chunks.values()])
        out[scene] = rec
        os.makedirs(OUT, exist_ok=True)
        json.dump(out, open(f'{OUT}/teacher_check.json', 'w'), indent=1)
        print(scene, json.dumps(rec['volume']), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--norm', default=NORM)
    A = ap.parse_args()
    assert all(SPLIT_OF[s] in ('train', 'val') for s in A.scenes)
    main(A.scenes, A.norm)
