---
name: hoi4-focus-icon-skill
description: Generate Hearts of Iron IV / Kaiserreich-style focus and national spirit icons (transparent RGBA PNG, 576x496) with the HOI4 V2.2 LoRA on a local ComfyUI (OpenMOSS MOSS-Image base). Use when the user asks for HOI4 gfx, 国策图标, 国家精神图标, KR/KX style icons, portrait focus icons (银灰金属浮雕肖像), themed focus icon sets (e.g. 盐政改革 / 自治大纲 / 国防与物资), or wants a submitted portrait turned into a KR-style metallic relief focus icon.
---

# HOI4 Focus Icon Skill (V2.2)

Generate HOI4-style focus / national-spirit icons (透明底 PNG) with a local ComfyUI running the **OpenMOSS MOSS-Image-SFT** base model + the **HOI4 V2.2 LoRA** (`hoi4_v2_2_final.safetensors`, Release `v2.2.0`).

## When to use

- User asks for a HOI4 gfx / 国策图标 / 国家精神图标 in KR (Kaiserreich), KX (Kaiserredux) or vanilla style.
- User gives a theme (e.g. "盐政改革", "自治大纲", "吸引华侨投资") and wants candidates + a transparent final PNG.
- User wants a portrait-element focus icon (KR "portrait focus icon": silver-grey metallic relief portrait in an oval gold-rimmed blue enamel medallion).
- User submits a portrait image and wants it re-rendered from scratch into a KR-style metallic relief focus icon (img2img).
- User asks to regenerate/fix an existing icon (e.g. wrong flag pattern, touching border, leftover background).

## Prerequisites (not included in this repo)

1. **ComfyUI** running locally (default `http://127.0.0.1:8199`) with the MOSS-Image nodes.
2. **Base model** — OpenMOSS MOSS-Image-SFT int8 ConvRot repack (files expected by `workflows/hoi4_focus_api.json`: `moss_image_sft_int8_convrot.safetensors`, `qwen3.5_9b_int8_convrot.safetensors`, `flux2-vae_small.safetensors`). Download it separately from its official model page and review its license.
3. **LoRA weights** — download `hoi4_v2_2_final.safetensors` from this repo's GitHub Release `v2.2.0` into ComfyUI `models/loras/`:
   ```bash
   python scripts/fetch_lora.py --dest "<ComfyUI>/models/loras"
   ```
   (`fetch_lora.py` downloads from the Release and verifies SHA-256 against `configs/lora_info.json`.)
4. Python 3.10+ with `numpy` and `pillow` (`pip install -r scripts/requirements.txt`).

## Workflow

1. **Write the prompt** using `references/prompt_templates.md`:
   - KR (default): `hoi4_focus, national focus icon, Kaiserreich style, <subject>, polished bronze and gold laurel wreath with an ornate metallic frame, rich crimson and navy blue enamel, strong glossy highlights and dramatic lighting, the whole emblem fits inside the frame with empty margins, isolated on a flat dark charcoal background. No lettering.`
   - KX **only if the user explicitly asks for "KX风格"**: `Kaiserredux style, bold cartoon illustration with thick dark outlines and vivid flat colors, ...`
   - vanilla: `vanilla style, ...`
   - Portrait focus: insert `portrait focus icon, silver grey metallic relief portrait of ...` (see templates).
   - Flags: describe the flag pattern explicitly (see `references/flag_prompt_spec.md`); otherwise the model may draw approximate patterns. Add the flag-error negatives from that file.
   - Negative (default): `landscape, photograph, scene, text, letters, watermark, words, nameplate, text box, muted colors, pastel colors, cropped objects, map, Kaiserredux style, thick dark outlines, comic style`
2. **Generate candidates** (2 candidates per theme is recommended):
   ```bash
   python scripts/generate_icon.py --theme "a large bright white salt mound beside a wooden salt cart, a brass balance scale weighing silver ingots and salt cakes, a stack of leather-bound ledgers" \
     --style kr --seed 20270226 --out out/salt_raw_20270226.png
   ```
   Options: `--portrait` (prepend portrait phrase), `--flag bsws|five|none`, `--strength 0.7` (default), `--width 576 --height 496`, `--lora hoi4_v2_2_final.safetensors`, `--host`, `--workflow`, `--api`.
   - **img2img from a submitted portrait** (re-render from scratch in KR metallic relief):
     `--init <image> --denoise 0.75 --comfy-input "<ComfyUI>/input"` with the portrait prompt and `--portrait`.
3. **Finalize** the chosen candidate to a transparent deliverable:
   ```bash
   python scripts/finalize_icon.py --raw out/salt_raw_20270226.png --name salt_reform --outdir outputs/salt_reform --min-component 200
   ```
   Produces `<name>_nobg.png` (transparent RGBA), `_nobg_c122` (contrast variant), `_nobg_native100(_x4)`, `_nobg_on_dark`, `_nobg_review` (QA sheet), `_nobg_stats.json`.
4. **QA** — accept a deliverable only if `keying.touches_border == false`, `fringe_opaque_px == 0`, `edge_residual_bg_frac` is small (<0.002), `holes_keyed == 0`, and the review sheet looks clean (no leftover background, no halo, no gibberish lettering). If a candidate touches the border, pick another seed or scale the raw image to ~93% and center it on the charcoal background before finalizing.

## Prompt rules & known behaviour

- **Portrait elements**: use `portrait focus icon` + `silver grey metallic relief portrait of <person>` + `gold circular frame` + `laurel wreath`; historical figures only; do NOT generate real living people or political-sensitive content.
- **Flags**: always describe pattern explicitly:
  - Blue Sky White Sun Red Earth: `two blue sky white sun red earth flags on either side (red field with blue canton in the upper hoist containing a white twelve-rayed sun)`
  - Five-color flag: `two five-color flags on either side (five equal horizontal stripes from top to bottom red, yellow, blue, white and black)`
  - Negatives for flags: `yellow sun, five-pointed star on flag, blue flag with red stripes, distorted flag pattern, wrong flag emblem` (BSWS) / `wrong stripe order, six stripes, blue canton, white sun, distorted flag pattern, wrong flag emblem` (five-color).
- **No lettering**: the model sometimes adds pseudo-text on books/scrolls/letters. Add `text, letters, words, writing, scribble, gibberish text, title on book` to the negative, and prefer candidates with blank surfaces.
- **Portrait img2img**: denoise 0.55–0.65 keeps some colour; 0.75–0.80 gives full silver-grey metallic relief; 0.80+ changes likeness more.
- **Flags on portrait icons**: with explicit flag wording the model renders correct patterns; without it, flag patterns are approximate.

## Files

- `references/prompt_templates.md` — copy-paste templates (KR/KX/vanilla/portrait/flags/negative)
- `references/flag_prompt_spec.md` — exact flag specs & prompt phrases
- `references/v2_2_validation.md` — V2.2 acceptance metrics summary
- `references/themes.md` — theme ideas & example subjects
- `scripts/generate_icon.py` — prompt builder + ComfyUI txt2img/img2img client
- `scripts/comfy_runner.py` — low-level ComfyUI HTTP client used by generate_icon.py
- `scripts/finalize_icon.py`, `scripts/postprocess_icons.py`, `scripts/soften_outer_shadow.py` — keying, shadow softening, variants, QA sheet
- `scripts/fetch_lora.py` — download + SHA-256 verify the LoRA from GitHub Release
- `workflows/hoi4_focus_api.json` — ComfyUI API workflow (uses `hoi4_v2_2_final.safetensors`, strength 0.7)
- `configs/lora_info.json` — model metadata / checksum

## Limits & license

- Weights: **non-commercial fan content only** — see `LICENSE-WEIGHTS.md` (attribution to Paradox Interactive, Kaiserreich, Kaiserredux, LKMT, RMC; no redistribution of game/mod assets; derivatives under the same terms).
- Code/docs: MIT (`LICENSE`).
- No game or mod image assets are included; training data statistics are documented in `references/v2_2_validation.md`.
- This is an unofficial fan tool, not affiliated with or endorsed by Paradox Interactive or any mod team.
