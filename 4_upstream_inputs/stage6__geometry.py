"""Final geometry of Stage 6 (user decision 2026-11-28, scheme A), used by the training cache and every later step.
Per encoding group: depth scale = S1 = median |real| / |pred| over the valid temporal baselines (scale_diag.baselines);
the same scale for every view of the group. No focal correction, no single-camera fallback.
Reliability (no LiDAR): flagged (reported only, the sample stays) if the share of valid temporal baselines < 0.8 or
(P90 - P10) / median of their ratios > 0.5. Unreliable: valid share < 0.5 (extreme pose failure; in train + val this is
only the back group of nus_1074 chunk 4) -> the modes using this group are not trained on that chunk and are listed
separately in evaluation. The focal-corrected version used by focal_diag.py is geometry_s1f.py."""
from scale_diag import extract, baselines
from model import *

FLAG_VALID, FLAG_DISP, EXTREME_VALID = 0.8, 0.5, 0.5


def s1_of(sc, P):
    """(S1 or None, reliability dict) of one encoding."""
    B = baselines(sc, P)[0]
    t = [b for b in B if b['kind'] == 'temporal']
    ratio = np.array([b['lr'] / b['lp'] for b in t if b['valid']])
    share = len(ratio) / len(t)
    disp = float((np.percentile(ratio, 90) - np.percentile(ratio, 10)) / np.median(ratio)) if len(ratio) else None
    flagged = share < FLAG_VALID or disp is None or disp > FLAG_DISP
    return (float(np.median(ratio)) if len(ratio) else None), dict(valid_share=share, dispersion=disp, flagged=bool(flagged))


def encode_group(model, sc, kfs, cams, keep_tokens=False):
    """-> (P, per-view depth scale tensor, info). keep_tokens: raw token groups in P['G'] (list of (views, G))."""
    P = extract(model, sc, kfs, cams, keep_tokens)
    s, rel = s1_of(sc, P)
    assert s is not None, f'{sc.name} {kfs[0]} {cams}: no valid temporal baseline'
    info = dict(S1=s, reliable=bool(rel['valid_share'] >= EXTREME_VALID), **rel)
    return P, torch.full((len(P['views']),), s, device='cuda', dtype=torch.float32), info
