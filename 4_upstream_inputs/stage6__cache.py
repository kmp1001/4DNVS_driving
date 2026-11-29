"""Frozen-DGGT feature extraction -> fp16 cache.  usage: cache.py SCENE [SCENE ...]   -> stage6/cache/<scene>/c<k>/
  dino.pt    DINO-0 patch tokens, once per camera image: [8 keyframes, 6 cams, 777, 1024] fp16
  <group>.pt (mono / front / back): views, attn = Frame-4 + Global-11 [n,777,2048] fp16, depth [n,294,518] fp32 (fp16 depth moves points across voxel borders: scripts/fp16.py)
             (predicted units), static = packed bits (non-sky & dynamic logit < 0.5), scale_ego (translation ratio of the
             group's reference camera: front groups CAM_FRONT, back group CAM_BACK), scale_lidar (diagnostic)
Also measured: time / peak memory of every DGGT pass, whether DINO-0 is identical across input groupings, one direct
48-image attempt, cache sizes.  -> stage6/results/cache_<gpu>.json"""
import shutil, sys, time
from model import *


@torch.no_grad()
def extract(model, sc, kfs, cams):
    inp = load_inputs(sc, kfs, cams)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    G = encode(model, inp['images'])
    H, Wd = inp['images'].shape[-2:]
    depth = run_depth(model.depth_head, G, H, Wd)[0][0, ..., 0]
    dy = run_dyn(model.instance_head, G, H, Wd)[0, ..., 0]
    pose = run_camera(model.camera_head, G)
    torch.cuda.synchronize(); dt = time.time() - t
    ext, intr = pose_encoding_to_extri_intri(pose, (H, Wd))
    sky = inp['masks'].cuda().permute(0, 2, 3, 1)
    static = (sky == 0).any(-1) & (dy < 0.5)
    return dict(inp=inp, G=G, depth=depth, static=static, w2c=ext[0], t=dt, peak=torch.cuda.max_memory_allocated() / 2**30)


def scales(sc, e):
    """ego: |real| / |predicted| translation of the reference camera (first camera of the group) relative to its first
    frame, moved > 0.5 m. lidar: median LiDAR / depth over the reference camera keyframes."""
    ref = e['inp']['cams'][0] if e['inp']['cams'][0] == 0 else 5
    idx = [i for i, (t, c) in enumerate(e['inp']['views']) if c == ref]
    bottom = torch.tensor([0., 0, 0, 1], device='cuda').expand(len(idx), 1, 4)
    c2w = torch.linalg.inv(torch.cat([e['w2c'][idx], bottom], 1).double())
    gt = torch.from_numpy(np.stack([sc.c2w[e['inp']['views'][i][0], ref] for i in idx])).cuda()
    tp = (torch.linalg.inv(c2w[0]) @ c2w)[:, :3, 3].norm(dim=1)
    tg = (torch.linalg.inv(gt[0]) @ gt)[:, :3, 3].norm(dim=1)
    ego = float(tg[tg > 0.5].sum() / tp[tg > 0.5].sum())
    r = []
    for i in idx:
        t, c = e['inp']['views'][i]
        d = sc.lidar_depth(t, c).cuda()
        m = (d > 0) & (d < 80) & (sc.seg(t, c).cuda() != SKY_CLASS)
        r.append(d[m] / e['depth'][i][m])
    return ego, float(torch.cat(r).median())


if __name__ == '__main__':
    scenes = sys.argv[1:]
    model = load_model('waymo')
    torch.cuda.empty_cache()
    base_mem = torch.cuda.memory_allocated() / 2**30
    out = dict(gpu=torch.cuda.get_device_name(), model_memory_gb=base_mem, passes=[], dino_sharing=[], files=[], direct48=None)
    for name in scenes:
        sc = Scene6(name)
        for k, kfs in sc.chunks.items():
            d = f'{CACHE}/{name}/c{k}'
            os.makedirs(d, exist_ok=True)
            dino = torch.zeros(8, 6, GH * GW, 1024, dtype=torch.float16)
            kept = {}
            for group, cams in GROUP_CAMS.items():
                t = time.time()
                e = extract(model, sc, kfs, cams)
                t_total = time.time() - t
                ego, lid = scales(sc, e)
                attn = torch.cat([e['G']['frame4'], e['G']['glob11']], -1)
                tok = e['G']['dino0']
                for i, (t_, c) in enumerate(e['inp']['views']):
                    if group != 'mono':
                        dino[kfs.index(t_), c] = tok[i].half().cpu()
                if group == 'mono':
                    kept['mono'] = tok.cpu()
                if group == 'front':                       # same front images, other grouping
                    a, b = kept['mono'], tok[0::3].cpu()
                    out['dino_sharing'].append(dict(scene=name, chunk=k, pair='front images: mono vs 3-view group',
                                                    max_abs_diff=float((a - b).abs().max()), token_abs_mean=float(a.abs().mean()),
                                                    fp16_identical=float((a.half() == b.half()).float().mean()),
                                                    attn_note='Frame-4 / Global-11 are stored per group'))
                    kept['front_attn'] = attn[0::3].cpu()
                    x, y = kept['mono_attn'], kept['front_attn']
                    out['dino_sharing'][-1].update(frame4_cos=float(F.cosine_similarity(x[..., :1024], y[..., :1024], dim=-1).mean()),
                                                   glob11_cos=float(F.cosine_similarity(x[..., 1024:], y[..., 1024:], dim=-1).mean()))
                if group == 'mono':
                    kept['mono_attn'] = attn.cpu()
                save = dict(views=e['inp']['views'], attn=attn.half().cpu().clone(), depth=e['depth'].float().cpu().clone(),
                            static=torch.from_numpy(np.packbits(e['static'].cpu().numpy())), scale_ego=ego, scale_lidar=lid)
                torch.save(save, f'{d}/{group}.pt')
                out['passes'].append(dict(scene=name, chunk=k, group=group, images=len(e['inp']['views']), forward_s=e['t'],
                                          with_image_loading_s=t_total, peak_gb=e['peak'], scale_ego=ego, scale_lidar=lid))
                out['files'].append(dict(scene=name, chunk=k, file=group, bytes=os.path.getsize(f'{d}/{group}.pt')))
                del e, attn, tok, save
                torch.cuda.empty_cache()
            torch.save(dino, f'{d}/dino.pt')
            out['files'].append(dict(scene=name, chunk=k, file='dino', bytes=os.path.getsize(f'{d}/dino.pt')))
            if out['direct48'] is None:
                try:
                    e = extract(model, sc, kfs, [0, 1, 2, 3, 4, 5])
                    out['direct48'] = dict(ok=True, forward_s=e['t'], peak_gb=e['peak'])
                    del e
                except torch.cuda.OutOfMemoryError as ex:
                    out['direct48'] = dict(ok=False, error=str(ex).split('\n')[0])
                torch.cuda.empty_cache()
            print(name, k, flush=True)
    json.dump(out, open(f'{S6}/results/cache_{torch.cuda.get_device_name().split()[-1]}.json', 'w'), indent=1)
    print('done', out['direct48'])
