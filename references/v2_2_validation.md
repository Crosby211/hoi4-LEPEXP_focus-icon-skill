# V2.2 Validation Summary

Model: `hoi4_v2_2_final.safetensors` (V2.2 portrait-element specialisation, step 7000, trained on 10,175 rows: vanilla 5,165 / Kaiserreich 3,267 / Kaiserredux 1,487 / RMC 256; 20 curated portrait-emblem samples at weight 12 with `portrait focus icon` + `silver grey metallic relief portrait` captions).

## Fixed-prompt grid (12 prompts × 8 adapters = 96 images, ComfyUI, strength 0.7, 576×496)

| Adapter | touches border | fringe px | mean edge residual | holes | mean specks | opaque frac |
|---|---|---|---|---|---|---|
| v2_1_final | 0/12 | 0 | 0.152% | 0 | 29.6 | 0.564 |
| v2_2_final | 0/12 | 0 | 0.173% | 0 | 29.2 | 0.571 |

General icon quality is on par with V2.1 final (no regression from the portrait specialisation).

## Required tests (18 images)

- Portrait + Blue Sky White Sun Red Earth flags (explicit wording): 8/8 flags correct; portraits rendered as silver-grey metallic relief; no border touches, fringe 0.
- Portrait + five-color flag (explicit wording): v2_2_final stripe order correct (red, yellow, blue, white, black); v2_1_final showed an order error in one case.
- Pure flag icons: both patterns correct (BSWS; five-color stripes).
- KR/KX style regression: KR = glossy metal emblem without cartoon bleed; KX = thick-outline flat cartoon; separation holds.

## Memorization check (12 validation images vs 10,175 training images, 64×64 silhouette cosine)

| metric | v2_2_final | v2_1_final | training-set leave-one-out baseline |
|---|---|---|---|
| top-1 p50 | 0.4426 | 0.4607 | 0.5481 |
| top-1 max | 0.6551 | 0.6393 | p90 0.9141 / max 0.9901 |
| verdict | no reproduction detected | no reproduction detected | — |

## Known limitations

- Without explicit flag descriptions, flag patterns are approximate.
- Pseudo-text may appear on books, scrolls and letters; use the negative terms in `references/prompt_templates.md` and prefer candidates with blank surfaces.
- Portrait img2img likeness vs metallic-relief strength trade-off: denoise 0.55–0.65 keeps colour, 0.75–0.80 gives full silver relief.
