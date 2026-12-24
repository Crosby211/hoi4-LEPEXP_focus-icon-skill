# hoi4-LEPEXP_focus-icon-skill (V2.2)

A portable **Agent Skill** for generating Hearts of Iron IV / Kaiserreich-style **focus & national spirit icons** (transparent RGBA PNG, 576×496) with a local ComfyUI (OpenMOSS MOSS-Image-SFT base + **HOI4 V2.2 LoRA**).

> Unofficial fan content. Not affiliated with or endorsed by Paradox Interactive or any mod team. Non-commercial use only — see [License](#license).

## What's inside

| Path | Description |
|---|---|
| `SKILL.md` | Skill entry point (trigger conditions, workflow, prompt rules, QA) |
| `references/` | Prompt templates, flag pattern spec, V2.2 validation summary, theme ideas |
| `scripts/` | `generate_icon.py` (txt2img/img2img), `comfy_runner.py`, `finalize_icon.py`, `postprocess_icons.py`, `soften_outer_shadow.py`, `fetch_lora.py` |
| `workflows/hoi4_focus_api.json` | ComfyUI API workflow (LoRA `hoi4_v2_2_final.safetensors`, strength 0.7) |
| `configs/lora_info.json` | LoRA metadata, SHA-256, recommended parameters |

**LoRA weights are not stored in git** (198 MB > GitHub's 100 MB file limit). Download `hoi4_v2_2_final.safetensors` from the **Release `v2.2.0`** of this repository.

## Install

1. Have a local **ComfyUI** with the OpenMOSS **MOSS-Image-SFT** base model (int8 ConvRot repack: `moss_image_sft_int8_convrot.safetensors`, `qwen3.5_9b_int8_convrot.safetensors`, `flux2-vae_small.safetensors`) — obtain separately from the official model page and review its license.
2. Download the LoRA into ComfyUI `models/loras/`:
   ```bash
   git clone https://github.com/Crosby211/hoi4-LEPEXP_focus-icon-skill.git
   cd hoi4-LEPEXP_focus-icon-skill
   pip install -r scripts/requirements.txt
   python scripts/fetch_lora.py --dest "<ComfyUI>/models/loras"
   ```
3. (Optional) Use the folder as an Agent Skill: keep `SKILL.md` at the folder root and install the folder into your agent's skills directory.

## Quick start

```bash
# 1) generate a KR-style candidate
python scripts/generate_icon.py \
  --theme "a large bright white salt mound beside a wooden salt cart, a brass balance scale weighing silver ingots and salt cakes, a stack of leather-bound ledgers with a brass abacus and a red official seal" \
  --style kr --seed 20270226 --out out/salt_raw.png

# 2) finalize to a transparent PNG (+ variants + QA sheet)
python scripts/finalize_icon.py --raw out/salt_raw.png --name salt_reform --outdir outputs/salt_reform --min-component 200
```

- Styles: `--style kr` (default, `Kaiserreich style`), `--style kx` (only when KX style is explicitly requested), `--style vanilla`.
- Portrait icons: add `--portrait` and describe the person; flags: `--flag bsws|five` (explicit pattern wording is required for accurate flags — see `references/flag_prompt_spec.md`).
- img2img from a submitted portrait: `--init portrait.png --denoise 0.75 --comfy-input "<ComfyUI>/input"` (use with `--portrait`).
- Default generation parameters: strength 0.7, 576×496, 30 steps, CFG 3.0, Euler/simple.

## Documentation

- `SKILL.md` — full agent workflow, prompt rules, QA criteria
- `references/prompt_templates.md` — copy-paste prompt templates & negatives
- `references/flag_prompt_spec.md` — Blue Sky White Sun Red Earth / Five-color flag specs and prompt phrases
- `references/v2_2_validation.md` — V2.2 acceptance results (metrics, memorization check, style regression)
- `references/themes.md` — theme ideas

## License

- **Code & docs**: MIT — see `LICENSE`.
- **LoRA weights** (`hoi4_v2_2_final.safetensors` and Release assets): **HOI4 Fan Content – Non-Commercial** — see `LICENSE-WEIGHTS.md`. Attribution: Paradox Interactive (Hearts of Iron IV), Kaiserreich, Kaiserredux, LKMT submod (Workshop 3131170989), RMC community asset pack. No commercial use; no redistribution of game/mod assets; derivatives under the same terms; no generation of real living persons or political-sensitive content.
- **Base model**: OpenMOSS MOSS-Image-SFT is not distributed here; its license governs use together with this LoRA.
