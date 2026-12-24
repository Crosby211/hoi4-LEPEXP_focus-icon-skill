"""One-shot finalizer for a generated HOI4 icon: key background -> soften outer shadow -> variants.

Implements the delivery convention:
  * final deliverable is a transparent RGBA PNG (<name>_nobg.png) with the charcoal background
    removed (dark-part-safe keying: tol_in 8, tol_out 18, shadow_margin 2) and the outer shadow
    rim softened (band 14, chroma <= 12, lum <= 34) with the alpha>0 footprint unchanged;
  * derivatives: +22% local contrast (_nobg_c122, alpha unchanged), 100x100 native preview
    (_nobg_native100), 4x nearest preview on checker, game-dark composite, QA review sheet,
    merged stats JSON.

Usage:
    python scripts/finalize_icon.py --raw raw.png --name my_icon --outdir outputs/my_icon
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import postprocess_icons as pp  # noqa: E402
from soften_outer_shadow import soften  # noqa: E402

DARK = (24, 24, 26)
LIGHT = (232, 232, 232)
MAGENTA = (255, 0, 255)


def checker(w: int, h: int, cell: int = 12, a=(210, 210, 210), b=(170, 170, 170)) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.where((((yy // cell) + (xx // cell)) % 2)[..., None] == 0, np.array(a, np.uint8), np.array(b, np.uint8)).astype(np.uint8)
    return Image.fromarray(arr, "RGB").convert("RGBA")


def over(rgba: Image.Image, bg) -> Image.Image:
    base = checker(*rgba.size) if bg == "checker" else Image.new("RGBA", rgba.size, tuple(bg) + (255,))
    return Image.alpha_composite(base, rgba).convert("RGB")


def bbox_of(alpha: np.ndarray, thr: int = 0) -> list[int] | None:
    ys, xs = np.where(alpha > thr)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tol-in", type=float, default=8.0)
    ap.add_argument("--tol-out", type=float, default=18.0)
    ap.add_argument("--shadow-margin", type=float, default=2.0)
    ap.add_argument("--band", type=float, default=14.0)
    ap.add_argument("--chroma", type=float, default=12.0)
    ap.add_argument("--lum", type=float, default=34.0)
    ap.add_argument("--contrast", type=float, default=0.22)
    ap.add_argument("--native", type=int, default=100)
    ap.add_argument("--min-component", type=int, default=0,
                    help="if >0, drop detached alpha>=16 components smaller than this many pixels before softening (keeps the largest component)")
    a = ap.parse_args()

    out = Path(a.outdir)
    diag = out / "diag"
    diag.mkdir(parents=True, exist_ok=True)
    raw_img = Image.open(a.raw).convert("RGB")
    raw_rgb = np.asarray(raw_img, dtype=np.uint8)

    hard_rgba, key_stats = pp.key_background(raw_rgb, bg="auto", tol_in=a.tol_in, tol_out=a.tol_out, shadow_margin=a.shadow_margin)
    dropped_components: list[dict] = []
    if a.min_component > 0:
        from collections import deque
        hard_rgba = hard_rgba.copy()
        am = hard_rgba[..., 3] >= 16
        H, W = am.shape
        lab = np.zeros((H, W), np.int32)
        cur = 0
        comps: list[tuple[int, int, list[tuple[int, int]]]] = []
        for y in range(H):
            for x in range(W):
                if am[y, x] and lab[y, x] == 0:
                    cur += 1
                    q = deque([(y, x)])
                    lab[y, x] = cur
                    pts: list[tuple[int, int]] = []
                    while q:
                        cy, cx = q.popleft()
                        pts.append((cy, cx))
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                ny, nx = cy + dy, cx + dx
                                if 0 <= ny < H and 0 <= nx < W and am[ny, nx] and lab[ny, nx] == 0:
                                    lab[ny, nx] = cur
                                    q.append((ny, nx))
                    comps.append((len(pts), cur, pts))
        comps.sort(key=lambda t: -t[0])
        for area, cid, pts in comps[1:]:
            if area < a.min_component:
                for cy, cx in pts:
                    hard_rgba[cy, cx, 3] = 0
                ys = [p[0] for p in pts]
                xs = [p[1] for p in pts]
                dropped_components.append({"area": area, "bbox": [min(xs), min(ys), max(xs) + 1, max(ys) + 1]})
        if dropped_components:
            # also clear faint halo pixels (<16) that are not adjacent to any kept alpha>=16 pixel
            kept = hard_rgba[..., 3] >= 16
            kd = kept.copy()
            for _ in range(3):
                kd2 = kd.copy()
                kd2[1:, :] |= kd[:-1, :]
                kd2[:-1, :] |= kd[1:, :]
                kd2[:, 1:] |= kd[:, :-1]
                kd2[:, :-1] |= kd[:, 1:]
                kd = kd2
            faint = (hard_rgba[..., 3] > 0) & (~kept) & (~kd)
            hard_rgba[faint, 3] = 0
            key_stats = dict(key_stats)
            key_stats["dropped_small_components"] = dropped_components
            key_stats["dropped_small_components_px"] = int(sum(c["area"] for c in dropped_components))
    hard_img = Image.fromarray(hard_rgba, "RGBA")
    hard_img.save(diag / f"{a.name}_keyed_hard.png")

    final_rgba, rim, _, _ = soften(raw_rgb, hard_rgba, band=a.band, chroma_max=a.chroma, lum_max=a.lum)
    final_img = Image.fromarray(final_rgba, "RGBA")
    final_path = out / f"{a.name}_nobg.png"
    final_img.save(final_path)

    alpha_h = hard_rgba[..., 3].astype(np.int32)
    alpha_f = final_rgba[..., 3].astype(np.int32)
    soften_stats = {
        "params": {"band": a.band, "chroma_max": a.chroma, "lum_max": a.lum},
        "rim_px": int(rim.sum()),
        "alpha_changed_px": int((alpha_f != alpha_h).sum()),
        "semi_px_before": int(((alpha_h > 0) & (alpha_h < 255)).sum()),
        "semi_px_after": int(((alpha_f > 0) & (alpha_f < 255)).sum()),
        "bbox_alpha_gt0_before": bbox_of(alpha_h, 0),
        "bbox_alpha_gt0_after": bbox_of(alpha_f, 0),
        "bbox_alpha_gt32_before": bbox_of(alpha_h, 32),
        "bbox_alpha_gt32_after": bbox_of(alpha_f, 32),
    }
    footprint_ok = soften_stats["bbox_alpha_gt0_before"] == soften_stats["bbox_alpha_gt0_after"]

    # derivatives
    c122 = Image.fromarray(pp.local_contrast(final_rgba, amount=a.contrast), "RGBA")
    c122.save(out / f"{a.name}_nobg_c122.png")
    nat = final_img.resize((a.native, a.native), Image.Resampling.LANCZOS)
    nat.save(out / f"{a.name}_nobg_native{a.native}.png")
    nat4 = over(nat, "checker").resize((a.native * 4, a.native * 4), Image.Resampling.NEAREST)
    nat4.save(out / f"{a.name}_nobg_native{a.native}_x4.png")
    over(final_img, DARK).save(out / f"{a.name}_nobg_on_dark.png")

    # QA review sheet 4 x 3
    cw, ch, lab = 288, 248, 20
    sheet = Image.new("RGB", (cw * 4, (ch + lab) * 3), (22, 22, 24))
    dr = ImageDraw.Draw(sheet)

    def put(idx: int, im: Image.Image, text: str) -> None:
        r, c = divmod(idx, 4)
        x, y = c * cw, r * (ch + lab)
        dr.text((x + 6, y + 4), text, fill=(232, 232, 232))
        t = im.convert("RGB")
        t.thumbnail((cw - 8, ch - 8), Image.Resampling.LANCZOS)
        sheet.paste(t, (x + (cw - t.width) // 2, y + lab + (ch - t.height) // 2))

    b = soften_stats["bbox_alpha_gt0_after"]
    midy = (b[1] + b[3]) // 2
    crop = (max(0, b[0] - 26), max(0, midy - 64), min(final_img.width, b[0] + 110), min(final_img.height, midy + 64))
    zoom_hard = over(hard_img, "checker").crop(crop)
    zoom_final = over(final_img, "checker").crop(crop)
    mask = Image.fromarray(np.dstack([final_rgba[..., 3]] * 3), "RGB")
    put(0, raw_img, "1 raw render (input, charcoal bg)")
    put(1, over(hard_img, "checker"), "2 keyed hard (tol_out %g) on checker" % a.tol_out)
    put(2, over(final_img, "checker"), "3 FINAL transparent on checker")
    put(3, over(final_img, LIGHT), "4 FINAL on light grey")
    put(4, over(final_img, DARK), "5 FINAL on game dark (24,24,26)")
    put(5, over(final_img, MAGENTA), "6 FINAL on magenta")
    put(6, over(c122, "checker"), "7 contrast +%d%% (alpha unchanged)" % round(a.contrast * 100))
    put(7, nat4, "8 native %dx%d x4 on checker" % (a.native, a.native))
    put(8, zoom_hard.resize((zoom_hard.width * 2, zoom_hard.height * 2), Image.Resampling.NEAREST), "9 left-edge zoom: hard keyed")
    put(9, zoom_final.resize((zoom_final.width * 2, zoom_final.height * 2), Image.Resampling.NEAREST), "10 left-edge zoom: FINAL softened")
    put(10, mask, "11 final alpha mask")
    put(11, over(final_img, "checker").resize((final_img.width * 2, final_img.height * 2), Image.Resampling.LANCZOS), "12 FINAL 2x on checker")
    sheet.save(out / f"{a.name}_nobg_review.png")

    merged = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_raw": str(Path(a.raw).resolve()).replace("\\", "/"),
        "final_png": str(final_path.resolve()).replace("\\", "/"),
        "params": {"bg": "auto", "tol_in": a.tol_in, "tol_out": a.tol_out, "shadow_margin": a.shadow_margin,
                   "soften_band": a.band, "soften_chroma_max": a.chroma, "soften_lum_max": a.lum, "contrast": a.contrast,
                   "min_component": a.min_component},
        "keying": key_stats,
        "outer_shadow_softening": soften_stats,
        "footprint_unchanged": bool(footprint_ok),
        "final_alpha": {
            "transparent_frac": round(float((alpha_f == 0).mean()), 4),
            "semi_frac": round(float(((alpha_f > 0) & (alpha_f < 255)).mean()), 4),
            "opaque_frac": round(float((alpha_f == 255).mean()), 4),
        },
    }
    (out / f"{a.name}_nobg_stats.json").write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"final": str(final_path), "footprint_unchanged": footprint_ok, "keying": key_stats, "softening": soften_stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
