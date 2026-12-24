"""Post-process ComfyUI icons: key out the flat charcoal background, check edges, make
native-size previews, and build a +22% local-contrast variant.

The model renders every icon on a dark charcoal background (training composite colour
RGB(42,41,38); the rendered colour drifts slightly per image, so it is estimated from the
four image corners).  Around the icon the rendered background darkens smoothly like a
soft drop shadow, so colour distance alone cannot separate "background shadow" from
"dark iron part of the icon" (both are 20-40 levels away from the corner colour).  Keying
therefore combines two cues:

  * a max-min flood from the image border may only pass through pixels that are within
    `tol_out` of the background colour and locally smooth (max channel step to a
    4-neighbour <= `grad_max`), or very close to the background colour regardless of
    gradient; for every reachable pixel it computes the highest "valley floor" (the
    darkest luminance along the best path from the border).  A pixel is background when
    its luminance is at most `shadow_margin` levels above that floor: the smooth drop
    shadow is flooded down to its darkest point, while the icon edge rising out of the
    shadow valley stops the flood, so dark iron parts survive;
  * the 2-px band just inside the icon boundary (the anti-aliased edge) gets a matte
    alpha estimated by projecting the pixel colour onto the segment
    background -> nearest opaque icon colour (alpha = ((C-BG)·(F-BG))/|F-BG|^2, clamped),
    with a fallback colour-distance ramp when that projection is degenerate; colour is
    then decontaminated (C = a*F + (1-a)*BG  ->  F) so no charcoal fringe stays;
  * the original RGB is kept in a separate file, the contrast variant only scales local
    luminance contrast (unsharp mask on RGB, amount 0.22 = +22 %) and never touches alpha.

CLI:
  python scripts/postprocess_icons.py key --in raw.png --out keyed.png [--bg 42,41,38]
  python scripts/postprocess_icons.py sheet --items sheet_items.json --out sheet.png
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BG_DEFAULT = (42, 41, 38)


# ----------------------------------------------------------------------------- keying
def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, constant_values=False)
        out = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return out


def detect_bg(rgb_u8: np.ndarray, patch: int = 12) -> tuple[tuple[float, float, float], float]:
    """Median colour of the four corner patches + max channel std inside them."""
    rgb = rgb_u8[..., :3].astype(np.float32)
    corners = np.concatenate([
        rgb[:patch, :patch].reshape(-1, 3), rgb[:patch, -patch:].reshape(-1, 3),
        rgb[-patch:, :patch].reshape(-1, 3), rgb[-patch:, -patch:].reshape(-1, 3),
    ])
    med = np.median(corners, axis=0)
    return tuple(float(v) for v in med), float(corners.std(axis=0).max())


def _propagate_colors(rgb: np.ndarray, known: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Fill unknown pixels with the mean colour of their known 8-neighbours, `steps` times."""
    F = rgb.copy()
    k = known.copy()
    H, W = k.shape
    for _ in range(steps):
        if k.all():
            break
        acc = np.zeros_like(F)
        cnt = np.zeros((H, W), np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ys = slice(max(dy, 0), H + min(dy, 0))
                xs = slice(max(dx, 0), W + min(dx, 0))
                yt = slice(max(-dy, 0), H + min(-dy, 0))
                xt = slice(max(-dx, 0), W + min(-dx, 0))
                kk = k[ys, xs]
                acc[yt, xt] += F[ys, xs] * kk[..., None]
                cnt[yt, xt] += kk
        new = (~k) & (cnt > 0)
        if not new.any():
            break
        F[new] = acc[new] / cnt[new][:, None]
        k |= new
    return F, k


def local_gradient(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel max absolute channel step to the 4-neighbours (levels, float32)."""
    g = np.zeros(rgb.shape[:2], np.float32)
    dx = np.abs(np.diff(rgb, axis=1)).max(-1)
    dy = np.abs(np.diff(rgb, axis=0)).max(-1)
    g[:, :-1] = np.maximum(g[:, :-1], dx)
    g[:, 1:] = np.maximum(g[:, 1:], dx)
    g[:-1, :] = np.maximum(g[:-1, :], dy)
    g[1:, :] = np.maximum(g[1:, :], dy)
    return g


def _flood_hmin(rgb: np.ndarray, dist: np.ndarray, tol_out: float, tol_in: float, margin: float,
                grad_max: float) -> np.ndarray:
    """Background flood that tolerates the soft drop shadow around the icon.

    The rendered background darkens smoothly from the corner colour toward the icon (a
    drop-shadow gradient, 20-40 levels deep).  A plain colour flood would either stop in
    the shadow (leaving a dark halo) or swallow dark iron parts of the icon.  Two gates:

    * smoothness gate - the flood may only enter pixels that are locally smooth
      (max channel step to a 4-neighbour <= grad_max) or very close to the background
      colour (dist < tol_in).  The shadow is smooth; icon outlines are real edges;
    * valley gate - for every reachable pixel we compute the highest "valley floor"
      g(p) = max over border->p paths of min luminance on the path (max-min / widest-path
      search, Dijkstra with a max-heap).  A pixel is background only when its luminance is
      at most `margin` levels above that floor: a monotone shadow descent is flooded all
      the way to its darkest point, while the far side of the valley - a dark gear tooth
      rising out of the shadow - is not."""
    H, W = dist.shape
    grad = local_gradient(rgb)
    L = rgb.mean(-1).astype(np.float32).ravel()
    ok = ((dist < tol_out) & ((grad <= grad_max) | (dist < tol_in))).ravel()
    g = np.full(H * W, -1.0, np.float32)
    heap: list[tuple[float, int]] = []
    border = np.unique(np.concatenate([
        np.arange(W), (H - 1) * W + np.arange(W),
        np.arange(H) * W, np.arange(H) * W + (W - 1)]))
    for idx in border.tolist():
        if ok[idx]:
            g[idx] = L[idx]
            heap.append((-float(L[idx]), idx))
    heapq.heapify(heap)
    while heap:
        neg, idx = heapq.heappop(heap)
        cur = -neg
        if cur < g[idx] - 1e-4:
            continue
        y, x = divmod(idx, W)
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < H and 0 <= nx < W:
                n = ny * W + nx
                if not ok[n]:
                    continue
                v = cur if cur < L[n] else float(L[n])
                if v > g[n] + 1e-4:
                    g[n] = v
                    heapq.heappush(heap, (-v, n))
    g = g.reshape(H, W)
    L2 = L.reshape(H, W)
    return (g >= 0) & (L2 <= g + margin)


def key_background(rgb_u8: np.ndarray, bg=BG_DEFAULT, tol_in: float = 8.0, tol_out: float = 52.0,
                   hole_min_area: int = 0, hole_std: float = 2.0, edge_px: int = 2,
                   shadow_margin: float = 5.0, grad_max: float = 4.0, min_component: int = 24):
    """Return (rgba uint8, stats dict). `bg` may be None / "auto": the background colour is
    then estimated from the four image corners (the model's charcoal drifts per image).
    See the module docstring for the flood / matte rules."""
    if bg is None or bg == "auto":
        bg, _ = detect_bg(rgb_u8)
    rgb = rgb_u8[..., :3].astype(np.float32)
    bgv = np.array(bg, np.float32)
    dist = np.sqrt(((rgb - bgv) ** 2).sum(-1))
    H, W = dist.shape

    # 1) outside background: smoothness-gated max-min flood from the border (tolerates the
    #    soft drop shadow, stops where the icon rises out of the shadow valley)
    bgmask = _flood_hmin(rgb, dist, tol_out, tol_in, shadow_margin, grad_max)

    # 1b) absorb isolated background-noise specks that the gradient test left behind:
    #     very-bg-coloured pixels that touch the flooded region and are not part of a
    #     larger non-bg component
    speck = (dist < tol_in) & ~bgmask
    if speck.any():
        lbl_known = ~bgmask
        # simple 8-connected components over non-bg pixels; components of size <= 4 that
        # lie within tol_in of bg and touch the flood are background noise
        visited = np.zeros((H, W), bool)
        ys, xs = np.nonzero(speck)
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            if visited[y0, x0]:
                continue
            comp = [(y0, x0)]
            visited[y0, x0] = True
            stack = [(y0, x0)]
            touches = False
            while stack:
                cy, cx = stack.pop()
                for ny in (cy - 1, cy, cy + 1):
                    for nx in (cx - 1, cx, cx + 1):
                        if 0 <= ny < H and 0 <= nx < W:
                            if bgmask[ny, nx]:
                                touches = True
                            elif speck[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                stack.append((ny, nx))
                                comp.append((ny, nx))
            if touches and len(comp) <= 4:
                cy = [c[0] for c in comp]
                cx = [c[1] for c in comp]
                bgmask[cy, cx] = True

    # 2) enclosed flat holes (optional, off by default: a dark flat icon interior is
    #    indistinguishable from background seen through a ring, so only the border flood
    #    is trusted unless the caller asks for hole keying)
    flat = (dist < tol_in) & ~bgmask
    holes = 0
    if hole_min_area > 0:
        visited = np.zeros_like(flat)
        ys, xs = np.nonzero(flat)
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            if visited[y0, x0]:
                continue
            comp = [(y0, x0)]
            visited[y0, x0] = True
            stack = [(y0, x0)]
            while stack:
                cy, cx = stack.pop()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < H and 0 <= nx < W and flat[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
                        comp.append((ny, nx))
            if len(comp) >= hole_min_area:
                cy = [c[0] for c in comp]
                cx = [c[1] for c in comp]
                vals = rgb[cy, cx]
                if float(vals.std(axis=0).max()) < hole_std:
                    bgmask[cy, cx] = True
                    holes += 1

    # 3) matte for the 2-px anti-aliased band inside the icon boundary: project each edge
    #    pixel onto background -> nearest opaque (core) colour
    near = _dilate(bgmask, edge_px) & ~bgmask
    core = ~bgmask & ~near
    alpha = np.ones((H, W), np.float32)
    alpha[bgmask] = 0.0
    fallback = np.clip((dist - tol_in) / max(tol_out - tol_in, 1e-3), 0.0, 1.0)
    if near.any():
        F, known = _propagate_colors(rgb, core, edge_px + 2)
        v = F - bgv                                   # background -> foreground colour
        dv = rgb - bgv
        denom = (v * v).sum(-1)
        vlen = np.sqrt(denom)
        aproj = np.clip((dv * v).sum(-1) / np.maximum(denom, 1e-3), 0.0, 1.0)
        resid = np.sqrt(((dv - aproj[..., None] * v) ** 2).sum(-1))
        # projection is trusted when the core colour is far enough from the background and
        # the pixel really lies on the background->core colour line
        trust = near & known & (vlen > 10.0) & (resid <= np.maximum(14.0, 0.30 * vlen))
        alpha[near] = fallback[near]
        alpha[trust] = aproj[trust]
    # a near pixel that is nearly background-coloured stays (almost) transparent
    alpha[near & (dist < tol_in)] = np.minimum(alpha[near & (dist < tol_in)], fallback[near & (dist < tol_in)])

    # 3b) drop tiny isolated opaque islands (leftover shadow blobs between teeth, noise
    #     specks) that are not attached to the icon silhouette
    dropped = 0
    if min_component > 0:
        visible = alpha > 0.02
        seen = np.zeros((H, W), bool)
        for y0, x0 in zip(*np.nonzero(visible)):
            if seen[y0, x0]:
                continue
            comp = [(y0, x0)]
            seen[y0, x0] = True
            stack = [(int(y0), int(x0))]
            while stack:
                cy, cx = stack.pop()
                for ny in (cy - 1, cy, cy + 1):
                    if ny < 0 or ny >= H:
                        continue
                    for nx in (cx - 1, cx, cx + 1):
                        if 0 <= nx < W and visible[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
                            comp.append((ny, nx))
            if len(comp) < min_component:
                cy = [c[0] for c in comp]
                cx = [c[1] for c in comp]
                alpha[cy, cx] = 0.0
                bgmask[cy, cx] = True
                dropped += 1

    semi = (alpha > 0.02) & (alpha < 0.999)
    out_rgb = rgb.copy()
    a = alpha[semi][:, None]
    out_rgb[semi] = np.clip((rgb[semi] - (1.0 - a) * bgv) / np.maximum(a, 0.05), 0, 255)
    out_rgb[bgmask] = 0.0

    rgba = np.dstack([out_rgb, alpha * 255.0]).round().clip(0, 255).astype(np.uint8)

    # 4) edge / quality statistics
    opaque = alpha >= 0.5
    yy, xx = np.nonzero(opaque)
    bbox = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1] if len(xx) else None
    border = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
    corner = np.concatenate([
        rgb[:12, :12].reshape(-1, 3), rgb[:12, -12:].reshape(-1, 3),
        rgb[-12:, :12].reshape(-1, 3), rgb[-12:, -12:].reshape(-1, 3),
    ])
    after = np.sqrt(((out_rgb - bgv) ** 2).sum(-1))
    edge_band = _dilate(bgmask, 1) & opaque  # opaque pixels touching the keyed background
    fringe = edge_band & (dist < tol_in)
    stats = {
        "size": [W, H],
        "bg": [round(float(v), 2) for v in bg],
        "bg_flat_std_rgb": round(float(corner.std(axis=0).max()), 2),
        "bg_flat_mean_rgb": [round(float(v), 1) for v in corner.mean(axis=0)],
        "bg_flat_median_rgb": [round(float(v), 1) for v in np.median(corner, axis=0)],
        "border_transparent_frac": round(float((border == 0).mean()), 4),
        "bg_frac": round(float(bgmask.mean()), 4),
        "holes_keyed": holes,
        "specks_dropped": dropped,
        "opaque_frac": round(float(opaque.mean()), 4),
        "semi_frac": round(float(semi.mean()), 4),
        # opaque silhouette pixels that still carry background colour -> halo risk
        "edge_opaque_px": int(edge_band.sum()),
        "fringe_opaque_px": int(fringe.sum()),
        "fringe_opaque_frac": round(float(fringe.sum() / max(int(edge_band.sum()), 1)), 4),
        # semi-transparent edge pixels that still look like the background after decontamination
        "edge_residual_bg_frac": round(float((semi & (after < 12.0)).sum() / max(int(semi.sum()), 1)), 4),
        "bbox_xyxy": bbox,
        "touches_border": bool(bbox is not None and (bbox[0] == 0 or bbox[1] == 0 or bbox[2] == W or bbox[3] == H)),
    }
    return rgba, stats


def _gauss_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur (edge-replicated) on an (H, W) or (H, W, C) float array."""
    r = int(max(1, round(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    H, W = arr.shape[:2]
    squeeze = arr.ndim == 2
    a = arr[..., None] if squeeze else arr
    pad = np.pad(a, ((0, 0), (r, r), (0, 0)), mode="edge")
    tmp = np.zeros_like(a)
    for i, kv in enumerate(k):
        tmp += kv * pad[:, i:i + W]
    pad = np.pad(tmp, ((r, r), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(a)
    for i, kv in enumerate(k):
        out += kv * pad[i:i + H]
    return out[..., 0] if squeeze else out


def local_contrast(rgba_u8: np.ndarray, amount: float = 0.22, radius: float = 8.0) -> np.ndarray:
    """Raise local light/dark contrast by `amount` (0.22 = +22 %) with an unsharp mask on
    RGB; alpha is copied unchanged, so transparency and composition are preserved."""
    rgb = rgba_u8[..., :3].astype(np.float32)
    alpha = rgba_u8[..., 3]
    w = alpha.astype(np.float32) / 255.0
    # alpha-weighted blur so transparent black never bleeds into the edge estimate
    wa = _gauss_blur(w, radius)
    blur = _gauss_blur(rgb * w[..., None], radius) / np.maximum(wa[..., None], 1e-3)
    out = rgb + amount * (rgb - blur)
    # weight the boost by alpha so soft edge pixels do not get over-sharpened
    out = rgb * (1 - w[..., None]) + out * w[..., None]
    out = np.clip(out, 0, 255)
    out[alpha == 0] = 0
    return np.dstack([out, alpha]).round().astype(np.uint8)


def global_contrast(rgba_u8: np.ndarray, amount: float = 0.22, pivot: float = 128.0) -> np.ndarray:
    """Alternative reading of '+22 % contrast': a symmetric gain around mid grey."""
    rgb = rgba_u8[..., :3].astype(np.float32)
    alpha = rgba_u8[..., 3]
    out = np.clip((rgb - pivot) * (1.0 + amount) + pivot, 0, 255)
    return np.dstack([out, alpha]).round().astype(np.uint8)


# ----------------------------------------------------------------------------- sheets
def _checker(w: int, h: int, cell: int = 12) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((yy // cell) + (xx // cell)) % 2
    arr = np.where(m[..., None] == 0, np.array([200, 200, 200], np.uint8), np.array([140, 140, 140], np.uint8)).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def _font(size: int = 14):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _over(img_rgba: Image.Image, bg: Image.Image | tuple) -> Image.Image:
    if isinstance(bg, tuple):
        base = Image.new("RGB", img_rgba.size, bg)
    else:
        base = bg.convert("RGB").resize(img_rgba.size, Image.NEAREST)
    base.paste(img_rgba, (0, 0), img_rgba)
    return base


def _fit(img: Image.Image, w: int, h: int) -> Image.Image:
    return img.resize((w, h), Image.LANCZOS)


def native_size(mode: str) -> list[tuple[int, int]]:
    """In-game texture sizes the output is checked at (W, H)."""
    if mode == "focus":
        return [(100, 100)]  # user-specified display size for focus icons
    return [(60, 68), (65, 67)]  # KR / vanilla national spirit textures (most common originals)


def edge_window(keyed: Image.Image, win: int = 96, stride: int = 4) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the `win`-px window holding the most semi-transparent edge pixels."""
    alpha = np.asarray(keyed.convert("RGBA"))[..., 3].astype(np.float32) / 255.0
    semi = ((alpha > 0.03) & (alpha < 0.97)).astype(np.float32)
    H, W = semi.shape
    win = min(win, W, H)
    best, bx, by = -1.0, 0, 0
    for y in range(0, H - win + 1, stride):
        for x in range(0, W - win + 1, stride):
            s = float(semi[y:y + win, x:x + win].sum())
            if s > best:
                best, bx, by = s, x, y
    return bx, by, bx + win, by + win


def make_panel(raw_path: Path, keyed_path: Path, contrast_path: Path | None, label: str, mode: str,
               panel_h: int = 300, thumb: int = 280) -> Image.Image:
    raw = Image.open(raw_path).convert("RGB")
    keyed = Image.open(keyed_path).convert("RGBA")
    W = raw.width
    H = raw.height
    pad = 10
    cols: list[tuple[str, Image.Image]] = []
    cols.append(("raw (charcoal bg)", _fit(raw, thumb, thumb)))
    chk = _checker(thumb, thumb)
    cols.append(("keyed on checker", _over(_fit(keyed, thumb, thumb), chk)))
    cols.append(("keyed on game dark", _over(_fit(keyed, thumb, thumb), (24, 24, 26))))
    # edge zoom: densest anti-aliased edge window, raw vs keyed on magenta, nearest-neighbour 3x
    x0, y0, x1, y1 = edge_window(keyed, 96)
    zraw = raw.crop((x0, y0, x1, y1)).resize((thumb, thumb), Image.NEAREST)
    zkey = keyed.crop((x0, y0, x1, y1)).resize((thumb, thumb), Image.NEAREST)
    cols.append((f"edge raw zoom ({x0},{y0})", zraw))
    cols.append(("edge keyed on magenta", _over(zkey, (255, 0, 255))))
    for (nw, nh) in native_size(mode):
        nat = keyed.resize((nw, nh), Image.LANCZOS)
        sc = max(1, int(round(180 / max(nw, nh))))
        big = nat.resize((nw * sc, nh * sc), Image.NEAREST) if sc > 1 else nat
        cols.append((f"native {nw}x{nh} (x{sc} nearest)", _over(big, _checker(big.width, big.height, 6))))
    if contrast_path is not None and contrast_path.exists():
        c = Image.open(contrast_path).convert("RGBA")
        cols.append(("contrast +22% on dark", _over(_fit(c, thumb, thumb), (24, 24, 26))))
    cell_w = max(thumb, 130) + pad
    pw = pad + cell_w * len(cols)
    ph = 30 + panel_h + 34
    panel = Image.new("RGB", (pw, ph), (250, 250, 250))
    d = ImageDraw.Draw(panel)
    f = _font(14)
    fh = _font(16)
    d.text((pad, 6), label, fill=(10, 10, 10), font=fh)
    for i, (title, im) in enumerate(cols):
        x = pad + i * cell_w
        y = 30
        panel.paste(im, (x, y))
        d.text((x, y + panel_h + 4), title, fill=(40, 40, 40), font=f)
    return panel


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("key")
    k.add_argument("--in", dest="inp", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--contrast-out", default="")
    k.add_argument("--bg", default="auto", help="'auto' (corner estimate) or R,G,B")
    k.add_argument("--tol-in", type=float, default=8.0)
    k.add_argument("--tol-out", type=float, default=52.0)
    k.add_argument("--shadow-margin", type=float, default=5.0,
                   help="how many luminance levels above the shadow valley floor still count as background")
    k.add_argument("--grad-max", type=float, default=4.0,
                   help="max per-pixel channel step the background flood may cross (keeps dark icon parts)")
    k.add_argument("--contrast", type=float, default=0.22)
    k.add_argument("--stats", default="")
    k.add_argument("--mode", default="focus")
    s = sub.add_parser("sheet")
    s.add_argument("--items", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "key":
        bg = "auto" if a.bg == "auto" else tuple(int(v) for v in a.bg.split(","))
        rgb = np.asarray(Image.open(a.inp).convert("RGB"))
        rgba, stats = key_background(rgb, bg, a.tol_in, a.tol_out, shadow_margin=a.shadow_margin, grad_max=a.grad_max)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba, "RGBA").save(out)
        if a.contrast_out:
            c = local_contrast(rgba, a.contrast)
            Image.fromarray(c, "RGBA").save(a.contrast_out)
        if a.stats:
            Path(a.stats).write_text(json.dumps(stats, indent=1), encoding="utf-8")
        print(json.dumps(stats))
    elif a.cmd == "sheet":
        items = json.loads(Path(a.items).read_text(encoding="utf-8"))
        panels = []
        for it in items:
            p = make_panel(Path(it["raw"]), Path(it["keyed"]),
                           Path(it["contrast"]) if it.get("contrast") else None,
                           it.get("label", ""), it.get("mode", "focus"))
            panels.append(p)
        W = max(p.width for p in panels)
        H = sum(p.height for p in panels) + 8 * (len(panels) - 1)
        sheet = Image.new("RGB", (W, H), (255, 255, 255))
        y = 0
        for p in panels:
            sheet.paste(p, (0, y))
            y += p.height + 8
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(a.out)
        print(f"wrote {a.out} {sheet.size}")


if __name__ == "__main__":
    main()
