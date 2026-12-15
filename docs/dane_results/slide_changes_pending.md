# Slide changes waiting for the next deck build

The deck is not rebuilt until Matt says go. Each item below is already in the figures and the plan; the deck build
will pick up the figures, and the slide text in `build_slides.py` needs the edits listed.

Latest deck: `scratch/dane_paper/dane_movement_slides_v9.pptx` (2026-12-14; v8 with American spelling), built with

    uv run --with python-pptx --with pillow python code/dane/fig/paper_2026_12/build_slides.py \
        --template /Users/mib/Documents/Allen/talks/BWNM_20261007.pptx \
        --out scratch/dane_paper/dane_movement_slides_v9.pptx \
        --panels scratch/dane_paper/figures docs/dane_results/figures/paper_2026_12

## Nothing pending

Done in v8:
- Fig 4c: each bin drawn at the median time of its trials (the 20 to 60 s bin at 24 s), axis to 30 s; a slide line
  and notes on the distribution of the interval (starts at 5 s, no sharp upper edge).
- Lick rate without smoothing (plan section 14): Fig 4b slide note; Fig 6c slide numbers (−0.45, −0.25).
- Switch against stay (plan section 15): two new slides before the section 3 summary (`figS_switch` a–c, d–e); the
  summary bullet on DA's rewarded RPE slope qualified; the NE summary adds the switch line.
- Comparison with Su et al. (plan section 16): two supplementary slides at the end (`figS_su_compare` a–c, d–e).
