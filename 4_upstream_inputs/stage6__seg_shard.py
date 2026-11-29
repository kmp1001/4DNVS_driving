"""SegFormer sky / semantic masks for the listed prepared_s6 scenes: the body of scripts/prepare.py::segment (same
model, same sliding-window inference), restricted to these scenes so that shards can run in parallel.
usage: seg_shard.py nus_XXXX ..."""
import glob, os, sys
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

W = '/fs/gamma-projects/FFD3D/dggt_scene_20261127'


def segment():
    model = SegformerForSemanticSegmentation.from_pretrained(f'{W}/weights/segformer_b5_cityscapes').cuda().eval()
    mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1).cuda()
    for name in sys.argv[1:]:
        d = f'{W}/data/prepared_s6/{name}'
        files = sorted(glob.glob(f'{d}/images/*.jpg'))
        for i, f in enumerate(files):
            name = os.path.basename(f)[:-4]
            if os.path.exists(f'{d}/seg/{name}.png'):
                continue
            img = np.array(Image.open(f).convert('RGB'))
            h, w = img.shape[:2]
            # mmseg test pipeline of segformer.b5.1024x1024.city.160k: keep-ratio resize into (2048, 1024),
            # then slide inference, crop 1024, stride 768
            r = min(2048 / max(h, w), 1024 / min(h, w))
            nh, nw = int(h * r + 0.5), int(w * r + 0.5)
            x = torch.from_numpy(cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1)[None].float().cuda()
            x = (x - mean) / std
            C, S = 1024, 768
            logits = torch.zeros(1, 19, nh, nw, device='cuda'); cnt = torch.zeros(1, 1, nh, nw, device='cuda')
            for gy in range(max(nh - C + S - 1, 0) // S + 1):
                for gx in range(max(nw - C + S - 1, 0) // S + 1):
                    y2, x2 = min(gy * S + C, nh), min(gx * S + C, nw)
                    y1, x1 = max(y2 - C, 0), max(x2 - C, 0)
                    with torch.no_grad():
                        o = model(pixel_values=x[:, :, y1:y2, x1:x2]).logits
                    logits[:, :, y1:y2, x1:x2] += F.interpolate(o, size=(y2 - y1, x2 - x1), mode='bilinear', align_corners=False)
                    cnt[:, :, y1:y2, x1:x2] += 1
            cls = F.interpolate(logits / cnt, size=(h, w), mode='bilinear', align_corners=False).argmax(1)[0].byte().cpu().numpy()
            Image.fromarray(cls).save(f'{d}/seg/{name}.png')
            Image.fromarray(((cls == 10) * 255).astype(np.uint8)).save(f'{d}/sky_masks/{name}.png')
            if i % 50 == 0:
                print(d.split('/')[-1], i, len(files), flush=True)


if __name__ == '__main__':
    segment()
    print('seg done')
