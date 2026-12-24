# Flag Pattern Spec & Prompt Phrases

The model only draws accurate flag patterns when the pattern is described explicitly in the prompt. Without a pattern description it tends to produce approximate/hybrid flags.

## Blue Sky White Sun Red Earth (青天白日满地红)

- Field: red; canton (upper hoist, about 1/4 of the area): blue with a white twelve-rayed sun (white disc + 12 white triangular rays).
- Prompt phrase: `two blue sky white sun red earth flags on either side (red field with blue canton in the upper hoist containing a white twelve-rayed sun)`
- Negative: `yellow sun, five-pointed star on flag, blue flag with red stripes, distorted flag pattern, wrong flag emblem`

## Five-color flag (五色旗)

- Five equal horizontal stripes, top to bottom: red `#DE2119`, yellow `#FFC500`, blue `#08639C`, white `#FFFFFF`, black `#000000`.
- Prompt phrase: `two five-color flags on either side (five equal horizontal stripes from top to bottom red, yellow, blue, white and black)`
- Negative: `wrong stripe order, six stripes, blue canton, white sun, distorted flag pattern, wrong flag emblem`

## Verified behaviour (V2.2 final)

With the explicit phrases above, both patterns render correctly in KR portrait icons and in pure flag icons (see `references/v2_2_validation.md`).
