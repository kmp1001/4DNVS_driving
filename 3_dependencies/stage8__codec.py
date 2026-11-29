"""Part A: channel codec on the frozen stage-7 G0 (R3). Per token, no neighbourhood mixing:
  c = V_k^T (z - mu) + MLP_e(z)          MLP_e 128 -> 256 -> k   (GELU, last layer zero at start)
  z' = mu + V_k c + MLP_d(c)             MLP_d k -> 256 -> 128   (GELU, last layer zero at start)
mu, V_k: PCA of the training latents (fixed). Without the MLPs (pca_only) this is the zero-training PCA control."""
import sys
sys.path.append('/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage6/scripts')
from train_ae import *

G0 = '/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage7/results/r3/train/model_10000.pt'
LAT = '/scratch1/jlin1219/dggt_s8_g0lat'


class Codec(nn.Module):
    def __init__(self, pca, k, pca_only=False):
        super().__init__()
        self.register_buffer('mu', pca['mu'].float())
        self.register_buffer('V', pca['V'][:, :k].float().clone())
        self.pca_only = pca_only
        if not pca_only:
            self.enc, self.dec = mlp(128, 256, k), mlp(k, 256, 128)
            with torch.no_grad():
                for m in (self.enc, self.dec):
                    m[-1].weight.zero_(); m[-1].bias.zero_()

    def code(self, z):
        c = (z - self.mu) @ self.V
        return c if self.pca_only else c + self.enc(z)

    def forward(self, z):
        c = self.code(z)
        out = self.mu + c @ self.V.T
        return out if self.pca_only else out + self.dec(c)


def load_g0():
    net = SceneAE('G0').cuda().eval()
    net.load_state_dict(torch.load(G0))
    return net.requires_grad_(False)


class Compressed(nn.Module):
    """G0 with the codec between encoder and Gaussian decoder, same interface as SceneAE for eval_diag.run_chunk."""
    cfg, use_rgb = None, False

    def __init__(self, g0, codec):
        super().__init__()
        self.g0, self.codec = g0, codec

    def encode(self, d, c, ckpt=False):
        z, anchor = self.g0.encode(d, None)
        return self.codec(z), anchor

    def decode(self, z, anchor, ckpt=False):
        return self.g0.decode(z, anchor)
