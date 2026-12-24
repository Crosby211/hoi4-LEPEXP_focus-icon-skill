"""Soften the outer shadow transition of a keyed icon without changing its footprint.

The hard edge left by `postprocess_icons.key` comes from the 2-px matte band: the dark
shadow rim that the renderer painted around the silhouette ends abruptly (alpha 1 -> 0
within ~2 px).  This script keeps the silhouette, colours and the outer boundary of the
shadow exactly where they are, and only re-distributes alpha inside the neutral-dark rim
that is connected to the transparent background:

    alpha_new = smoothstep( d_out / (d_out + d_in) )

where d_out is the Euclidean distance to the nearest transparent pixel and d_in the
distance to the nearest non-rim (icon core or untouched interior) pixel.  Alpha therefore
falls smoothly from 1 at the core boundary to 0 at the outer shadow boundary, i.e. the
transition is softer while the spread (outer footprint) is unchanged.  Chromatic pixels
(coloured leaves, wheat, flag, metal, rope) are never modified.

Usage:
    python scripts/soften_outer_shadow.py --raw raw.png --keyed keyed.png --out out.png \
        [--band 14] [--chroma 12] [--lum 34] [--stats stats.json]
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

INF = 1e20


def _edt_1d_row(f: np.ndarray) -> np.ndarray:
    """Felzenszwalb & Huttenlocher exact 1-D squared distance transform of a 1-D array."""
    n = len(f)
    v = [0] * n
    z = [0.0] * (n + 1)
    k = 0
    v[0] = 0
    z[0] = -INF
    z[1] = INF
    for q in range(1, n):
        while True:
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
            if s <= z[k]:
                k -= 1
            else:
                break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = INF
    out = np.empty(n, dtype=np.float64)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        out[q] = (q - v[k]) ** 2 + f[v[k]]
    return out


def edt(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance (pixels) from every pixel to the nearest True pixel of `mask`."""
    f = np.where(mask, 0.0, INF).astype(np.float64)
    H, W = f.shape
    d = np.empty_like(f)
    for y in range(H):
        d[y] = _edt_1d_row(f[y])
    d = d.T
    for x in range(W):
        d[x] = _edt_1d_row(d[x])
    return np.sqrt(np.maximum(d.T, 0.0))


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _flood(passable: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """8-connected flood fill inside `passable` starting from `seeds`."""
    H, W = passable.shape
    seen = seeds & passable
    dq = deque(zip(*np.nonzero(seen)))
    while dq:
        y, x = dq.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and passable[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    dq.append((ny, nx))
    return seen


def soften(raw_rgb: np.ndarray, keyed_rgba: np.ndarray, band: float = 14.0, chroma_max: float = 12.0,
           lum_max: float = 34.0):
    rgb = raw_rgb.astype(np.float32)
    alpha = keyed_rgba[..., 3].astype(np.float32) / 255.0
    L = rgb.mean(-1)
    chroma = rgb.max(-1) - rgb.min(-1)
    transparent = alpha <= 0.004
    neutral_dark = (alpha > 0.004) & (chroma <= chroma_max) & (L <= lum_max)
    # shadow-like pixels reachable from the transparent background
    reach = _flood(transparent | neutral_dark, transparent)
    d_out = edt(transparent)
    rim = reach & neutral_dark & (d_out <= band)
    # "core" = everything that stays opaque: non-rim opaque pixels only (transparent pixels
    # must NOT count as core, otherwise d_in would collapse to d_out next to the boundary)
    core = (alpha > 0.004) & ~rim
    d_in = edt(core)
    t = d_out / np.maximum(d_out + d_in, 1e-6)
    a_soft = smoothstep(t)
    out_alpha = alpha.copy()
    out_alpha[rim] = a_soft[rim]
    rgba = keyed_rgba.copy()
    rgba[..., 3] = np.clip(np.round(out_alpha * 255.0), 0, 255).astype(np.uint8)
    return rgba, rim, d_out, d_in


def _bbox(a: np.ndarray, thr: int) -> list[int] | None:
    ys, xs = np.nonzero(a >= thr)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="charcoal-background source render (RGB)")
    ap.add_argument("--keyed", required=True, help="current transparent keyed icon (RGBA)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--band", type=float, default=14.0, help="max rim thickness (px) that may be softened")
    ap.add_argument("--chroma", type=float, default=12.0, help="max RGB chroma of shadow-like pixels")
    ap.add_argument("--lum", type=float, default=34.0, help="max luminance of shadow-like pixels")
    ap.add_argument("--stats", default="")
    a = ap.parse_args()
    raw = np.asarray(Image.open(a.raw).convert("RGB"))
    keyed = np.asarray(Image.open(a.keyed).convert("RGBA"))
    rgba, rim, d_out, d_in = soften(raw, keyed, a.band, a.chroma, a.lum)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out)
    a_old = keyed[..., 3]
    a_new = rgba[..., 3]
    changed = a_new != a_old
    semi_old = ((a_old > 2) & (a_old < 250)).sum()
    semi_new = ((a_new > 2) & (a_new < 250)).sum()
    st = {
        "size": [int(raw.shape[1]), int(raw.shape[0])],
        "params": {"band": a.band, "chroma_max": a.chroma, "lum_max": a.lum},
        "rim_px": int(rim.sum()),
        "alpha_changed_px": int(changed.sum()),
        "semi_px_before": int(semi_old),
        "semi_px_after": int(semi_new),
        "bbox_alpha_gt0_before": _bbox(a_old, 1),
        "bbox_alpha_gt0_after": _bbox(a_new, 1),
        "bbox_alpha_gt32_before": _bbox(a_old, 32),
        "bbox_alpha_gt32_after": _bbox(a_new, 32),
        "max_d_out_in_rim": round(float(d_out[rim].max()), 2) if rim.any() else 0.0,
    }
    if a.stats:
        Path(a.stats).write_text(json.dumps(st, indent=1), encoding="utf-8")
    print(json.dumps(st))


if __name__ == "__main__":
    main()
