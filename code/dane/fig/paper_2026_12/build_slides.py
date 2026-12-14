"""Slides for the DA/NE movement figures: one or two panels per slide, built from a slide list.

Each entry of ``SLIDES`` is a dict: ``title``; then either ``bullets`` (a text slide) or ``fig`` (an image
file, or a list of rows stacked top to bottom, a row being one file or a list side by side), ``old`` (the image shown until ``fig`` exists) and ``todo`` (text
for an empty box when neither exists); ``lines``
(up to four short lines under or beside the figure); ``notes`` (source and n, written to the speaker notes).

The deck takes its slide size, fonts and layouts from an existing PowerPoint file (``--template``), whose own
slides are dropped. Images are looked up in ``--panels`` first (redrawn panels), then in the repo's stored
figures (``docs/dane_results/figures``).

Runs on a laptop, not in the capsule (python-pptx is not in the image):

    uv run --with python-pptx --with pillow python code/dane/fig/paper_2026_12/build_slides.py \
        --template <talk.pptx> --out scratch/dane_paper/dane_movement_slides.pptx
"""
from __future__ import annotations

import argparse
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
STORED = os.path.join(REPO, "docs", "dane_results", "figures")
DECK = "deck_2026-12/"
GREY = RGBColor(0x7A, 0x7A, 0x7A)
TEXT_FONT, TEXT_PT, TITLE_PT = "Arial", 14, 30

# ---- the slides ---------------------------------------------------------------------------------------------
SLIDES = [
    dict(kind="title", title="DA, NE and movement in dynamic foraging",
         sub="Draft figures\nMatt Becker, 2026-12-14"),
    dict(title="Questions", bullets=[
        "How do DA and NE relate to movement, in the task and between trials?",
        "DA before the go cue follows expected reward. Is that movement, or earlier rewards?",
        "NE after the outcome is graded by reward prediction error (RPE). How much of that is movement?",
        "Is DA graded by RPE within rewarded and within unrewarded trials?"]),
    dict(title="Dataset", bullets=[
        "DA: dLight in lateral nucleus accumbens, 15 mice",
        "NE: GCaMP in locus coeruleus axons in prelimbic cortex, 9 to 10 mice",
        "Movement: motion energy (ME) of the bottom camera, and licks",
        "296 sessions of dynamic foraging; DA and NE z-scored per session",
        "One value per mouse; Wilcoxon signed-rank test over mice"]),

    # ---- 1: DA and NE against movement
    dict(title="Example session: DA, NE and motion energy", fig="fig1a.png", old=DECK + "slide06_example_session.png",
         notes="One minute of session 818586_2026-01-20 (900-960 s). Fig 1a."),
    dict(title="NE rises with every movement; DA rises at the go cue and the reward",
         fig=["fig1b.png", "fig1c.png"], old=DECK + "slide08_task_vs_between_trial_traces.png",
         lines=["Top: trials aligned to the go cue. Bottom: lick bouts and movements between trials"],
         notes="258 sessions; DA 15 mice, NE 9, ME 15. Fig 1b-c."),
    dict(title="Between trials NE responds to movement; DA shows no net response",
         fig="fig1d.png", old=DECK + "slide09_task_vs_between_trial_responses.png",
         lines=["NE: +0.39 to +0.56 z at every kind of movement between trials (9 of 9 mice)",
                "DA: −0.02 z at lick bouts (7 of 15 mice positive), +0.09 z at movement without licking",
                "Go cue without a response: DA +0.51 z, NE +0.51 z",
                "Response: mean 0 to 1 s minus mean −1 to −0.2 s"],
         notes="Fig 1d. DA at a lick bout has two phases (+0.2 z at onset, −0.25 z at 0.5 s) that average to zero."),
    dict(title="DA, NE, motion energy and licking over 90 s",
         fig="fig2a.png", old=DECK + "slide11_correlation_example_session.png",
         lines=["Lick bouts are shaded. The correlations on the next slide are computed over the whole "
                "session and again outside the shaded times"],
         notes="Session 800886_2025-09-03. Fig 2a."),
    dict(title="NE follows motion energy also outside licking; DA's correlations do not hold there",
         fig=[["fig2b.png", "fig2c.png", "fig2d.png"]], old=DECK + "slide12_correlation_coherence.png",
         lines=["NE and ME: r 0.53 over the session, 0.46 outside lick bouts (9 of 9 mice)",
                "DA and ME: 0.30, then 0.03. DA and NE: 0.21, then 0.03"],
         notes="DA-NE 127 sessions, 10 mice; DA-ME 15 mice; NE-ME 9 mice. Fig 2b-d."),
    dict(title="A regression of each signal on task events, licks and motion energy",
         fig="fig3a.png", old=DECK + "slide14_encoding_model_example.png",
         lines=["NE, 30 s of one session: the recorded trace, the fitted trace, and its three parts"],
         notes="Session 818586_2026-01-29. Fig 3a."),
    dict(title="Motion energy explains NE; task events explain DA",
         fig="fig3b.png", old=DECK + "slide15_variance_explained.png",
         lines=["NE: ME alone explains 0.40 of the variance; ME added last adds 0.24, events and licks under 0.01",
                "DA: events alone 0.40; added last, events add 0.11, licks 0.044, ME 0.015",
                "Variance explained in parts of each session left out of the fit"],
         notes="NE 9 mice, 111 fits; DA 15 mice, 392 fits; 258 sessions. Fig 3b."),
    dict(title="A movement model fitted only on time between trials",
         fig="fig3c.png", old="stage3/between_trial_kernel.png",
         lines=["Each signal is predicted from motion energy and lick rate, using only time between trials",
                "The fitted model is then applied to the movement during trials"],
         notes="557 site x session fits, 258 sessions. Fig 3c."),
    dict(title="Around the go cue movement predicts most of NE and little of DA",
         fig="fig3d.png", todo="Go-cue-aligned NE and DA: recorded trace and the trace predicted from movement",
         lines=["Recorded minus predicted, 0 to 2 s after the cue: DA +0.56 z (15 of 15 mice), NE +0.11 z (8 of 9)",
                "NE's first peak is about 0.45 z above the prediction; from 2 to 6 s NE matches it (−0.03 z)"],
         notes="NE 9 mice, 106 sessions; DA 15 mice, 258 sessions. New panel, Fig 3d."),
    dict(title="In the task NE's level matches the movement prediction; DA is above it in 15 of 15 mice",
         fig="fig3e.png", old=DECK + "slide17_between_trial_model_offset.png",
         lines=["Recorded minus predicted, go cue to outcome and outcome to 2 s",
                "NE: +0.04 and +0.07 z (not significant)",
                "DA: +0.32 and +0.44 z (15 of 15 mice)",
                "NE variance predicted in the task: 0.38; 0.19 when the model is fitted only far from trials"],
         notes="Fig 3e. Fitted far from trials: from 6.4 s after the outcome to 1.4 s before the next go cue."),
    dict(title="Summary: DA, NE and movement", bullets=[
        "NE rises with every movement, in the task and between trials",
        "NE follows motion energy over the whole session, also outside licking",
        "A movement model fitted between trials predicts NE's level during trials, not its first peak after the cue",
        "DA rises at the go cue and the reward, above what movement predicts",
        "To do: check for a fibre movement artefact with the isosbestic channel"]),

    # ---- 2: DA before the go cue
    dict(title="Before the go cue DA is higher when expected reward is higher",
         fig="fig4a.png", old="t_psth_q.png", todo="Go-cue-aligned DA and NE, trials split in three by expected reward",
         lines=["DA before the cue: −0.34, −0.23 and −0.03 z for low, middle and high expected reward",
                "NE: −0.20, −0.21 and −0.15 z"],
         notes="DA 24 sites, 251 sessions, 15 mice; NE 10 sites, 105 sessions, 9 mice. Fig 4a."),
    dict(title="After a reward DA stays raised for many seconds",
         fig="fig4b.png", todo="Outcome-aligned DA, NE, lick rate and motion energy out to 20 s, rewarded and unrewarded",
         lines=["DA, rewarded minus unrewarded: +0.45 z at 2 to 5 s, +0.28 at 5 to 10 s, +0.12 at 10 to 20 s "
                "(15 of 15 mice). The first peak of DA and NE is cut off",
                "Motion energy: +0.46, +0.18, +0.01. NE: +0.24, +0.08, −0.04",
                "Each trial ends at the next go cue: 28 % of trials remain at 10 s, 3 % at 20 s"],
         notes="258 sessions, 54,025 rewarded and 61,098 unrewarded trials; DA 15 mice, NE 9. New panel, Fig 4b."),
    dict(title="DA before the cue depends on the time since the last reward",
         fig="fig4c.png", old=DECK + "slide29_precue_by_previous_outcome.png",
         lines=["DA after a reward: +0.40 z at 5 to 6 s, +0.11 z at 13 to 20 s (15 of 15 mice)",
                "ME: +0.22 z at 5 to 7 s, gone by 13 s. NE: raised in one time bin only"],
         notes="DA 15 mice, NE 10, ME 15. Fig 4c."),
    dict(title="A model: every past outcome leaves a decaying trace, and the traces add",
         fig="fig4d.png", old="t4_example.png",
         lines=["One session: DA, the outcomes, and the sum of the traces left by earlier outcomes"],
         notes="Mouse 800886. Fig 4d."),
    dict(title="Only rewards leave a trace, and only in DA does it last",
         fig="fig4e.png", old=DECK + "slide30_reward_tail_kernels.png",
         lines=["DA: +0.43 z at 5 s after a reward, time constant about 6.6 s, +0.04 z at 36 s",
                "ME: +0.27 z, about 4.0 s. NE: within ±0.05 z after 7 s"],
         notes="DA 15 mice (296 sessions), NE 10 (132), ME 15 (258). Fig 4e."),
    dict(title="The summed traces predict DA after runs of rewards and of omissions",
         fig="fig4f.png", old="t5_streaks.png",
         lines=["Predicted for sessions left out of the fit",
                "Recorded against predicted: slope 1.01, r 0.99 (median over mice)",
                "From the last outcome alone: slope 1.31"],
         notes="DA 15 mice. Fig 4f."),
    dict(title="The summed traces account for DA's relation to expected reward",
         fig="fig5a.png", old="t6_q_bins.png",
         lines=["Recorded and predicted overlap for expected reward from 0 to 0.7",
                "Above 0.7 DA is 0.06 z over the prediction"],
         notes="110,461 trials, 251 sessions, DA 15 mice. Fig 5a."),
    dict(title="At equal time since the last reward, expected reward adds little",
         fig="fig5b.png", old="t7_time_by_q.png",
         lines=["Solid: recorded. Dashed: predicted from past rewards",
                "The groups differ by what the model predicts, except at 5 to 8 s (0.30 z recorded, 0.15 predicted)"],
         notes="15 mice. Fig 5b."),
    dict(title="Licking accounts for half of the first 10 s after a reward; motion energy for none",
         fig="fig5c.png", old="t2_lick_kernels.png",
         lines=["DA 5 to 10 s after a reward: 0.29 z; 0.12 z with licks in the model (15 of 15 mice); 0.26 z with ME",
                "From 15 to 50 s neither changes it"],
         notes="DA, sessions with usable ME, 15 mice. Fig 5c."),
    dict(title="Past rewards carry most of DA's relation to expected reward; movement carries little",
         fig="fig5d.png", old="t11_movement_control.png",
         lines=["Slope alone: 0.54. With movement: 0.44. With past rewards: 0.09. With both: 0.07",
                "* Movement here is three numbers per trial. A movement model as flexible as the reward "
                "model has not been tried"],
         notes="159,071 site-trials, 251 sessions, 15 mice. Fig 5d."),
    dict(title="Summary: DA before the go cue", bullets=[
        "DA before the cue follows expected reward; NE does not",
        "A reward leaves DA raised with a time constant of about 6.6 s, and successive rewards add",
        "That sum accounts for most of DA's relation to expected reward (slope 0.54 to 0.09)",
        "This is reward rate over seconds. The analysis cannot say whether it is a signal or a leftover",
        "To do: a movement model of equal flexibility; isosbestic check of the slow decay"]),

    # ---- 3: RPE at the outcome
    dict(title="Within an outcome, RPE is expected reward with the sign reversed",
         fig="fig6a.png", old="m1_expectation.png",
         lines=["Rewarded trials: RPE = 1 − expected reward", "Unrewarded trials: RPE = −expected reward"],
         notes="Fig 6a."),
    dict(title="NE after the choice is larger the less reward was expected",
         fig="fig6b.png", old="m2_ne.png",
         lines=["0 to 2 s after the choice, highest minus lowest RPE group: +0.19 z rewarded, +0.10 z unrewarded "
                "(9 of 9 mice each)",
                "NE before the cue differs little between groups (0.05 to 0.07 z)"],
         notes="10 sites, 9 mice. Fig 6b."),
    dict(title="Licking falls with RPE while NE rises; motion energy does not change",
         fig="fig6c.png", todo="Lick rate and motion energy in the same six RPE groups, choice-aligned",
         lines=["Lick rate 0 to 2 s, highest minus lowest RPE group: −0.43 licks/s rewarded (0 of 9 mice positive), "
                "−0.24 unrewarded (1 of 9)",
                "Motion energy: +0.03 and +0.01 (not significant)"],
         notes="9 NE mice, 105 sessions, 47,223 trials. New panel, Fig 6c. Per trial over all 15 mice the lick "
               "slope on RPE is −1.57 rewarded, −0.79 unrewarded."),
    dict(title="Movement predicts a third to a half of NE's difference between high and low RPE",
         fig="fig6d.png", todo="Choice-aligned NE for the highest and lowest RPE group: recorded, predicted from movement, remainder",
         lines=["Rewarded, highest minus lowest RPE group, 0 to 2 s: recorded +0.19 z, predicted from movement "
                "+0.07, remainder +0.13 (8 of 9 mice)",
                "Unrewarded: +0.10, +0.04, +0.05 (7 of 9 mice)"],
         notes="9 mice, 105 sessions, 31,694 trials. New panel, Fig 6d."),
    dict(title="About a third of NE's RPE slope on rewarded trials goes with movement",
         fig="fig6e.png", old=DECK + "slide21_rpe_slope_movement_controls.png",
         lines=["Rewarded: 0.29; 0.23 with movement covariates, 0.19 with the movement model, "
                "0.26 on trials matched for movement (9 of 9 mice each)",
                "Unrewarded: 0.11; 0.10, 0.06, 0.17",
                "Unrewarded with the level before the cue subtracted: 0.22; 0.02, 0.04, 0.09 (not detected)"],
         notes="9 mice, 105 sessions, 47,233 trials; matching keeps 80 % of trials. Fig 6e."),
    dict(title="On rewarded trials NE's RPE slope begins after the outcome",
         fig="fig6f.png", old=DECK + "slide22_rpe_slope_timecourse_rt03.png",
         lines=["Slope 0.2 to 0 s before the outcome:", "+0.39 on all trials (9 of 9 mice)",
                "+0.01 on trials with reaction time above 0.3 s"],
         notes="All: 111,805 trials; RT > 0.3 s: 15,898 trials (14 %), 246 sessions. Fig 6f."),
    dict(title="DA in six RPE groups: an offset before the cue, one level after an omission",
         fig=[["fig7a.png", "fig7b.png"]], old="m3_da.png",
         lines=["Before the cue DA is higher with higher expected reward: +0.35 z (rewarded), +0.38 z (unrewarded)",
                "After an omission every group reaches −0.59 to −0.61 z",
                "With the level before the cue subtracted, the omission dip looks graded"],
         notes="24 sites, 15 mice. Fig 7a-b."),
    dict(title="The offset before the cue is the trace of past rewards",
         fig="fig7c.png", todo="DA before the cue per RPE group, with the level predicted from past rewards",
         lines=["DA before the cue, highest minus lowest RPE group: −0.35 z rewarded, −0.38 z unrewarded",
                "Predicted from past rewards: −0.31 and −0.34 z, 89 % of the difference"],
         notes="DA 15 mice, 251 sessions, 111,766 trials. New panel, Fig 7c."),
    dict(title="On unrewarded trials DA's RPE slope changes sign with the baseline",
         fig="fig7d.png", old=DECK + "slide31_tail_removed_rpe_slopes.png",
         lines=["DA as recorded: −0.245. Past-reward prediction subtracted: +0.172 (13 of 15 mice). "
                "Level before the cue subtracted: +0.275 (15 of 15)",
                "Motion energy does the same: +0.004, +0.158, +0.209",
                "DA on rewarded trials: −0.54 as recorded; −0.14 and −0.01 with a baseline subtracted "
                "(not significant)"],
         notes="110,461 trials, 251 sessions; DA 15 mice, NE 9, ME 15. Fig 7d."),
    dict(title="After an omission DA falls to the same level wherever it started",
         fig="fig7e.png", todo="Lowest DA after an omission against the level DA started from, per mouse",
         lines=["Trials in fifths by the level predicted from past rewards: the level before the outcome "
                "rises by 0.34 z across fifths (15 of 15 mice)",
                "Lowest level 0 to 2 s after the omission: −0.88, −0.89, −0.90, −0.88, −0.84 z (not significant)",
                "Subtracting a starting level then makes the dip look graded. A lower limit of the sensor "
                "would give the same picture"],
         notes="58,466 unrewarded trials, 251 sessions, 15 mice. New analysis, Fig 7e."),
    dict(title="Summary: RPE at the outcome", bullets=[
        "NE is graded by RPE within rewarded trials in 9 of 9 mice, with every movement method",
        "Movement accounts for about a third of that slope (0.29 to between 0.19 and 0.26)",
        "On rewarded trials DA shows no positive RPE slope with any baseline",
        "On unrewarded trials the sign of DA's slope is set by the baseline",
        "After an omission DA falls to one level wherever it started, so a subtracted baseline reappears as a slope"]),

    # ---- the assembled figures
    dict(title="Figure 1", fig="fig1.png"), dict(title="Figure 2", fig="fig2.png"),
    dict(title="Figure 3", fig="fig3.png"), dict(title="Figure 4", fig="fig4.png"),
    dict(title="Figure 5", fig="fig5.png"), dict(title="Figure 6", fig="fig6.png"),
    dict(title="Figure 7", fig="fig7.png"),
]


# ---- building -----------------------------------------------------------------------------------------------
def _layout(prs, name):
    return next(l for l in prs.slide_layouts if l.name == name)


def _drop_slides(prs):
    ids = prs.slides._sldIdLst
    for sld in list(ids):
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)


def _find(name, panels):
    for root in (panels or []) + [STORED]:
        p = os.path.join(root, name)
        if os.path.exists(p):
            return p
    return None


def _text(slide, lines, x, y, w, h, size=TEXT_PT, color=None, align=None, anchor=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    if anchor is not None:
        tf.vertical_anchor = anchor
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = line
        r.font.name, r.font.size = TEXT_FONT, Pt(size)
        if color is not None:
            r.font.color.rgb = color
        if align is not None:
            p.alignment = align
        p.space_after = Pt(4)
    return box


def _todo(slide, text, x, y, w, h):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.background()
    box.line.color.rgb, box.line.width, box.line.dash_style = GREY, Pt(1), MSO_LINE.DASH
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Panel to come\n" + text
    r.font.name, r.font.size, r.font.color.rgb = TEXT_FONT, Pt(TEXT_PT), GREY


def _figure_slide(prs, s, panels):
    slide = prs.slides.add_slide(_layout(prs, "Title Only"))
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.3), Inches(12.1), Inches(1.05)
    t.text_frame.text = s["title"]
    t.text_frame.paragraphs[0].runs[0].font.size = Pt(TITLE_PT)
    lines = s.get("lines", [])
    # ``fig``: one image, or a list of rows stacked top to bottom; a row is one image or a list side by side
    want = s.get("fig") or []
    rows = [[r] if isinstance(r, str) else list(r) for r in ([want] if isinstance(want, str) else want)]
    rows = [[_find(f, panels) for f in r] for r in rows]
    state = "new"
    if not rows or any(f is None for r in rows for f in r):            # not all redrawn yet: the old image
        old = _find(s["old"], panels) if s.get("old") else None
        rows, state = ([[old]], "old") if old else ([], "empty")
    top, bottom, left, right = 1.45, 7.25, 0.6, 12.73
    aspects = []                                                        # per row: per-image width / height
    for r in rows:
        aspects.append([])
        for f in r:
            with Image.open(f) as im:
                aspects[-1].append(im.size[0] / im.size[1])
    # images in a row share a height, rows share a width; the block's aspect is width / total height
    aspect = 1 / sum(1 / sum(a) for a in aspects) if rows else None
    side = bool(lines) and aspect is not None and aspect < 1.5          # tall figure: text beside it
    text_h = 0 if (side or not lines) else 0.32 * len(lines) + 0.25 + 0.3 * sum(len(l) > 105 for l in lines)
    fx, fy, fw, fh = left, top, (7.6 if side else right - left), bottom - top - text_h
    if rows:
        w = min(fw, fh * aspect)
        px, y = (fx if side else fx + (fw - w) / 2), fy
        for r, a in zip(rows, aspects):
            h, x = w / sum(a), px
            for f, ai in zip(r, a):
                slide.shapes.add_picture(f, Inches(x), Inches(y), Inches(h * ai), Inches(h))
                x += h * ai
            y += h
        used_w, used_h = w, y - fy
    else:
        used_w, used_h = fw, min(fh, 4.6)
        _todo(slide, s.get("todo", s["title"]), fx, fy, used_w, used_h)
    if lines and side:
        _text(slide, lines, fx + used_w + 0.4, top + 0.3, right - (fx + used_w + 0.4), 4.5)
    elif lines:
        _text(slide, lines, left, fy + used_h + 0.15, right - left, text_h)
    if s.get("notes"):
        slide.notes_slide.notes_text_frame.text = s["notes"]
    return state


def build(template, out, panels=None):
    prs = Presentation(template)
    _drop_slides(prs)
    states = {"old": [], "empty": []}
    for s in SLIDES:
        if s.get("kind") == "title":
            slide = prs.slides.add_slide(_layout(prs, "Title Slide"))
            slide.shapes.title.text_frame.text = s["title"]
            slide.placeholders[1].text_frame.text = s["sub"]
        elif "bullets" in s:
            slide = prs.slides.add_slide(_layout(prs, "Title and Content"))
            slide.shapes.title.text_frame.text = s["title"]
            tf = slide.placeholders[1].text_frame
            for i, b in enumerate(s["bullets"]):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.text = b
                p.space_after = Pt(10)
        else:
            state = _figure_slide(prs, s, panels)
            if state in states:
                states[state].append(s["title"])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    prs.save(out)
    print(f"{len(SLIDES)} slides -> {out}")
    for k, label in (("old", "still showing the old image"), ("empty", "with an empty box")):
        print(f"{len(states[k])} slides {label}:")
        for m in states[k]:
            print("  ", m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True, help="PowerPoint file whose theme and layouts are used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--panels", nargs="*", default=None,
                    help="folders of panel images, looked up in this order before the stored figures")
    a = ap.parse_args()
    build(a.template, a.out, a.panels)
