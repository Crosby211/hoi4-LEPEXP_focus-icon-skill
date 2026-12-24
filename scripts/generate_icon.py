"""Generate a HOI4-style focus icon with the V2.2 LoRA on a local ComfyUI (MOSS-Image).

Builds the prompt from a subject + style (+ optional portrait / flag wording), runs the
ComfyUI workflow (txt2img or img2img from --init), saves the PNG.

Examples:
    python scripts/generate_icon.py --theme "a large bright white salt mound beside a wooden salt cart, a brass balance scale weighing silver ingots" --style kr --seed 20270226 --out out/salt.png
    python scripts/generate_icon.py --theme "a Chinese educator with round glasses and a moustache in a dark scholar's gown, with an open book and a school building" --portrait --flag bsws --seed 20270225 --out out/portrait.png
    python scripts/generate_icon.py --theme "..." --portrait --init init.png --denoise 0.75 --comfy-input "C:/ComfyUI/input" --out out/from_portrait.png
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import comfy_runner as cr  # noqa: E402

FRAME = ("polished bronze and gold laurel wreath with an ornate metallic frame, rich crimson and navy blue enamel, "
         "strong glossy highlights and dramatic lighting, the whole emblem fits inside the frame with empty margins, "
         "isolated on a flat dark charcoal background. No lettering.")
NEG_DEFAULT = ("landscape, photograph, scene, text, letters, watermark, words, nameplate, text box, muted colors, "
               "pastel colors, cropped objects, map, Kaiserredux style, thick dark outlines, comic style")
FLAGS = {
    "bsws": ("two blue sky white sun red earth flags on either side (red field with blue canton in the upper hoist containing a white twelve-rayed sun)",
             ", yellow sun, five-pointed star on flag, blue flag with red stripes, distorted flag pattern, wrong flag emblem"),
    "five": ("two five-color flags on either side (five equal horizontal stripes from top to bottom red, yellow, blue, white and black)",
             ", wrong stripe order, six stripes, blue canton, white sun, distorted flag pattern, wrong flag emblem"),
}
STYLES = {
    "kr": "Kaiserreich style",
    "vanilla": "vanilla style",
    "kx": "Kaiserredux style, bold cartoon illustration with thick dark outlines and vivid flat colors",
}


def build_prompt(subject: str, style: str, portrait: bool, flag: str) -> tuple[str, str]:
    parts = ["hoi4_focus, national focus icon", STYLES[style]]
    if portrait:
        parts.append("portrait focus icon")
    parts.append(subject.strip().rstrip("."))
    if portrait:
        parts.append("gold circular frame")
    if flag in FLAGS:
        parts.append(FLAGS[flag][0])
    if portrait:
        parts.append("red ribbon, golden laurel wreath")
    if style != "kx":
        parts.append(FRAME)
    else:
        parts.append("ornate red and gold wreath frame, the whole emblem fits inside the frame with empty margins, isolated on a flat dark charcoal background. No lettering.")
    prompt = ", ".join(p.strip().strip(",") for p in parts if p)
    neg = NEG_DEFAULT + (FLAGS[flag][1] if flag in FLAGS else "")
    if portrait:
        neg += ", deformed face, blurry face"
    return prompt, neg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", required=True, help="subject description (English works best)")
    ap.add_argument("--style", choices=list(STYLES), default="kr")
    ap.add_argument("--portrait", action="store_true", help="portrait focus icon (silver grey metallic relief portrait)")
    ap.add_argument("--flag", choices=["none", "bsws", "five"], default="none", help="explicit flag wording (bsws=Blue Sky White Sun Red Earth, five=five-color)")
    ap.add_argument("--seed", type=int, default=1917)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--height", type=int, default=496)
    ap.add_argument("--lora", default="hoi4_v2_2_final.safetensors")
    ap.add_argument("--strength", type=float, default=0.7)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default=cr.DEFAULT_HOST)
    ap.add_argument("--workflow", default=str(ROOT / "workflows" / "hoi4_focus_api.json"))
    ap.add_argument("--prompt", default="", help="override the full prompt")
    ap.add_argument("--negative", default="", help="override the full negative prompt")
    ap.add_argument("--init", default="", help="init image for img2img")
    ap.add_argument("--denoise", type=float, default=0.75)
    ap.add_argument("--comfy-input", default="", help="ComfyUI input directory (required for --init)")
    a = ap.parse_args()

    prompt, neg = build_prompt(a.theme, a.style, a.portrait, a.flag)
    if a.prompt:
        prompt = a.prompt
    if a.negative:
        neg = a.negative
    tpl = json.loads(Path(a.workflow).read_text(encoding="utf-8"))
    g = cr.build_graph(tpl, prompt=prompt, negative=neg, width=a.width, height=a.height, seed=a.seed,
                       lora=a.lora, strength=a.strength)
    ks = next(n for n in g.values() if n["class_type"] == "KSampler")
    ks["inputs"]["steps"] = a.steps
    ks["inputs"]["cfg"] = a.cfg
    if a.init:
        if not a.comfy_input:
            raise SystemExit("--init requires --comfy-input <ComfyUI input dir>")
        src = Path(a.init)
        dst_name = "skill_init_" + src.name
        shutil.copyfile(src, Path(a.comfy_input) / dst_name)
        vae_id = next(nid for nid, n in g.items() if n["class_type"] == "VAELoader")
        lat_id = ks["inputs"]["latent_image"][0]
        del g[lat_id]
        g["100"] = {"class_type": "LoadImage", "inputs": {"image": dst_name}}
        g["101"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["100", 0], "vae": [vae_id, 0]}}
        ks["inputs"]["latent_image"] = ["101", 0]
        ks["inputs"]["denoise"] = a.denoise
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    r = cr.run_graph(a.host, g, out, timeout=1800)
    print(json.dumps({"saved": str(out), "prompt": prompt, "negative": neg, "seconds": round(r.get("seconds", 0), 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
