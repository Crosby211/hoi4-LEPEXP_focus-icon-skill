# Prompt Templates (HOI4 Focus Icon V2.2)

All prompts start with the trigger sequence `hoi4_focus, national focus icon,` followed by a style phrase.

## Style phrases

| Style | Phrase | When to use |
|---|---|---|
| KR (default) | `Kaiserreich style` | default for all Chinese/Republic/vanilla-like icons |
| KX | `Kaiserredux style, bold cartoon illustration with thick dark outlines and vivid flat colors` | **only** when the user explicitly asks for "KX风格" / Kaiserredux style |
| vanilla | `vanilla style` | when the user asks for vanilla HOI4 style |

## Frame sentence (KR)

```
polished bronze and gold laurel wreath with an ornate metallic frame, rich crimson and navy blue enamel, strong glossy highlights and dramatic lighting, the whole emblem fits inside the frame with empty margins, isolated on a flat dark charcoal background. No lettering.
```

## Negative (default)

```
landscape, photograph, scene, text, letters, watermark, words, nameplate, text box, muted colors, pastel colors, cropped objects, map, Kaiserredux style, thick dark outlines, comic style
```

Add as needed:
- no gibberish lettering on books/scrolls/letters: `writing, scribble, gibberish text, title on book`
- portrait icons: `red flag, ribbon, red banner, deformed face, blurry face` (when no flags/ribbon are wanted) or keep the flag-error negatives below when flags are requested
- blurry results: `blurry, low detail`

## Portrait focus icon (KR metallic relief portrait)

```
hoi4_focus, national focus icon, Kaiserreich style, portrait focus icon, silver grey metallic relief portrait of <person description>, gold circular frame, <optional: flags>, red ribbon, golden laurel wreath, polished bronze and gold frame, rich crimson and navy blue enamel, strong glossy highlights and dramatic lighting, the whole emblem fits inside the frame with empty margins, isolated on a flat dark charcoal background. No lettering.
```

Person description examples:
- `a Chinese educator with round glasses and a moustache in a dark scholar's gown, with an open book and a school building`
- `a Chinese geologist in a field jacket with glasses, with a rock hammer and layered rock strata`
- `a Chinese railway engineer in a dark Western suit and peaked cap, with a steam locomotive, a railway track and a brass compass`
- `a Chinese scholar-industrialist in a traditional gown with round glasses and a moustache, with a cotton mill and a wheat sheaf`

Historical figures only. Do not generate real living persons or political-sensitive content.

## Flag phrases (must be explicit)

- Blue Sky White Sun Red Earth: `two blue sky white sun red earth flags on either side (red field with blue canton in the upper hoist containing a white twelve-rayed sun)`
  negatives: `yellow sun, five-pointed star on flag, blue flag with red stripes, distorted flag pattern, wrong flag emblem`
- Five-color flag: `two five-color flags on either side (five equal horizontal stripes from top to bottom red, yellow, blue, white and black)`
  negatives: `wrong stripe order, six stripes, blue canton, white sun, distorted flag pattern, wrong flag emblem`

## img2img from a submitted portrait

Build an init image: real colour portrait cut-out placed on a blue-enamel oval inside a clean background (gold-rimmed medallion + laurel + supplies), then run `generate_icon.py --init <init.png> --denoise 0.75 --comfy-input <ComfyUI>/input --portrait ...` with the portrait prompt above. Denoise 0.55–0.65 keeps colour; 0.75–0.80 gives full silver-grey metallic relief.
