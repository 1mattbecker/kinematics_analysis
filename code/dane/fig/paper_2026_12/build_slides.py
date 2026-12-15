"""Slides for the DA/NE movement figures: one or two panels per slide, built from a slide list.

Each entry of ``SLIDES`` is a dict: ``title``; then either ``bullets`` (a text slide) or ``fig`` (an image
file, or a list of two) and/or ``todo`` (text for an empty box where a panel is still to be drawn); ``lines``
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
    dict(title="Example session: DA, NE and motion energy", fig=DECK + "slide06_example_session.png",
         notes="One minute of session 818586_2026-01-20 (900-960 s). Plan Fig 1a."),
    dict(title="NE rises with every movement; DA rises at the go cue and the reward",
         fig=DECK + "slide08_task_vs_between_trial_traces.png",
         lines=["Top: trials aligned to the go cue (rewarded, unrewarded, no response)",
                "Bottom: lick bouts and movements between trials, aligned to their start"],
         notes="258 sessions; DA 15 mice, NE 9, ME 15. Plan Fig 1b-c."),
    dict(title="Between trials NE responds to movement; DA shows no net response",
         fig=DECK + "slide09_task_vs_between_trial_responses.png",
         lines=["NE: +0.39 to +0.56 z at every kind of movement between trials (9 of 9 mice)",
                "DA: −0.02 z at lick bouts (7 of 15 mice positive), +0.09 z at movement without licking",
                "Go cue without a response: DA +0.51 z, NE +0.51 z",
                "Response: mean 0 to 1 s minus mean −1 to −0.2 s"],
         notes="Plan Fig 1d. DA at a lick bout has two phases (+0.2 z at onset, −0.25 z at 0.5 s) that average to zero."),
    dict(title="DA, NE, motion energy and licking over 90 s",
         fig=DECK + "slide11_correlation_example_session.png",
         lines=["Lick bouts are shaded. The correlations on the next slide are computed over the whole "
                "session and again outside the shaded times."],
         notes="Session 800886_2025-09-03. Plan Fig 2a."),
    dict(title="NE follows motion energy also outside licking; DA's correlations do not hold there",
         fig=DECK + "slide12_correlation_coherence.png",
         lines=["NE and ME: r 0.53 over the session, 0.46 outside lick bouts (9 of 9 mice)",
                "DA and ME: 0.30, then 0.03. DA and NE: 0.21, then 0.03"],
         notes="DA-NE 127 sessions, 10 mice; DA-ME 15 mice; NE-ME 9 mice. Plan Fig 2b-d."),
    dict(title="A regression of each signal on task events, licks and motion energy",
         fig=DECK + "slide14_encoding_model_example.png",
         lines=["NE, 30 s of one session: the recorded trace, the fitted trace, and its three parts"],
         notes="Session 818586_2026-01-29. Plan Fig 3a."),
    dict(title="Motion energy explains NE; task events explain DA",
         fig=DECK + "slide15_variance_explained.png",
         lines=["NE: ME alone explains 0.40 of the variance; ME added last adds 0.24, events and licks under 0.01",
                "DA: events alone 0.40; added last, events add 0.11, licks 0.044, ME 0.015",
                "Variance explained in sessions left out of the fit"],
         notes="NE 9 mice, 111 fits; DA 15 mice, 392 fits; 258 sessions. Plan Fig 3b."),
    dict(title="A movement model fitted only on time between trials",
         fig="stage3/between_trial_kernel.png",
         lines=["Each signal is predicted from motion energy and lick rate, using only time between trials",
                "The fitted model is then applied to the movement during trials"],
         notes="557 site x session fits, 258 sessions. Plan Fig 3c. A diagram of the fitted times is to be added."),
    dict(title="Around the go cue the movement model predicts NE and falls short of DA",
         todo="Go-cue-aligned NE and DA: recorded trace and the trace predicted from movement",
         notes="New panel (plan Fig 3d)."),
    dict(title="In the task NE matches the movement prediction; DA is above it in 15 of 15 mice",
         fig=DECK + "slide17_between_trial_model_offset.png",
         lines=["Recorded minus predicted, go cue to outcome and outcome to 2 s",
                "NE: +0.04 and +0.07 z (not significant)",
                "DA: +0.32 and +0.44 z (15 of 15 mice)",
                "NE variance predicted in the task: 0.38; 0.19 when the model is fitted only far from trials"],
         notes="Plan Fig 3e. Fitted far from trials: from 6.4 s after the outcome to 1.4 s before the next go cue."),
    dict(title="Summary: DA, NE and movement", bullets=[
        "NE rises with every movement, in the task and between trials",
        "NE follows motion energy over the whole session, also outside licking",
        "A movement model fitted between trials predicts NE during trials",
        "DA rises at the go cue and the reward, above what movement predicts",
        "To do: check for a fibre movement artefact with the isosbestic channel"]),

    # ---- 2: DA before the go cue
    dict(title="Before the go cue DA is higher when expected reward is higher",
         fig="t_psth_q.png", todo="Go-cue-aligned DA and NE, trials split in three by expected reward",
         lines=["DA before the cue: −0.34, −0.23 and −0.03 z for low, middle and high expected reward",
                "NE: −0.20, −0.21 and −0.15 z"],
         notes="DA 24 sites, 251 sessions, 15 mice; NE 10 sites, 105 sessions, 9 mice. Plan Fig 4a."),
    dict(title="After a reward DA stays raised for many seconds",
         todo="Outcome-aligned DA, NE, lick rate and motion energy out to 20 s, rewarded and unrewarded",
         notes="New panel for DA and NE (plan Fig 4b)."),
    dict(title="DA before the cue depends on the time since the last reward",
         fig=DECK + "slide29_precue_by_previous_outcome.png",
         lines=["DA after a reward: +0.40 z at 5 to 6 s, +0.11 z at 13 to 20 s (15 of 15 mice)",
                "ME: +0.22 z at 5 to 7 s, gone by 13 s. NE: raised in one time bin only"],
         notes="DA 15 mice, NE 10, ME 15. Plan Fig 4c."),
    dict(title="A model: every past outcome leaves a decaying trace, and the traces add",
         fig=DECK + "slide28_example_session_precue_tail.png",
         lines=["One session: DA, the outcomes, and the sum of the traces left by earlier outcomes"],
         notes="Plan Fig 4d. This image is the earlier version; the newer one is drawn from the copied tables."),
    dict(title="Only rewards leave a trace, and only in DA does it last",
         fig=DECK + "slide30_reward_tail_kernels.png",
         lines=["DA: +0.43 z at 5 s after a reward, time constant about 6.6 s, +0.04 z at 36 s",
                "ME: +0.27 z, about 4.0 s. NE: within ±0.05 z after 7 s"],
         notes="DA 15 mice (296 sessions), NE 10 (132), ME 15 (258). Plan Fig 4e."),
    dict(title="The summed traces predict DA after runs of rewards and of omissions",
         fig="t5.png", todo="DA before the cue after runs of rewards and omissions, recorded and predicted",
         lines=["Predicted for sessions left out of the fit",
                "Recorded against predicted: slope 1.01, r 0.99 (median over mice)",
                "From the last outcome alone: slope 1.31"],
         notes="DA 15 mice. Plan Fig 4f."),
    dict(title="The summed traces account for DA's relation to expected reward",
         fig="t6.png", todo="DA before the cue by expected reward: recorded, predicted from past rewards, difference",
         lines=["Recorded and predicted overlap for expected reward from 0 to 0.7",
                "Above 0.7 DA is 0.06 z over the prediction"],
         notes="110,461 trials, 251 sessions, DA 15 mice. Plan Fig 5a."),
    dict(title="At equal time since the last reward, expected reward adds little",
         fig="t7.png", todo="DA before the cue against time since the last reward, split in three by expected reward",
         lines=["Solid: recorded. Dashed: predicted from past rewards",
                "The groups differ by what the model predicts, except at 5 to 8 s (0.31 z recorded, 0.15 predicted)"],
         notes="15 mice. Plan Fig 5b."),
    dict(title="Licking accounts for half of the first 10 s after a reward; motion energy for none",
         fig="t2.png", todo="DA after a reward with outcomes only, with ME onsets, and with licks in the model",
         lines=["DA 5 to 10 s after a reward: 0.29 z; 0.12 z with licks in the model (15 of 15 mice); 0.26 z with ME",
                "From 15 to 50 s neither changes it"],
         notes="DA, sessions with usable ME, 15 mice. Plan Fig 5c."),
    dict(title="Past rewards carry most of DA's relation to expected reward; movement carries little",
         fig="t11.png", todo="Slope of DA before the cue on expected reward, per mouse, with four sets of covariates",
         lines=["Slope alone: 0.54. With movement: 0.44. With past rewards: 0.09. With both: 0.07",
                "* Movement here is three numbers per trial. A movement model as flexible as the reward "
                "model has not been tried"],
         notes="311,928 site-trials, 251 sessions, 15 mice. Plan Fig 5d."),
    dict(title="Summary: DA before the go cue", bullets=[
        "DA before the cue follows expected reward; NE does not",
        "A reward leaves DA raised with a time constant of about 6.6 s, and successive rewards add",
        "That sum accounts for most of DA's relation to expected reward (slope 0.54 to 0.09)",
        "This is reward rate over seconds. The analysis cannot say whether it is a signal or a leftover",
        "To do: a movement model of equal flexibility; isosbestic check of the slow decay"]),

    # ---- 3: RPE at the outcome
    dict(title="Within an outcome, RPE is expected reward with the sign reversed",
         fig="m1.png", todo="RPE against expected reward (Q of the chosen side), with the trial groups used next",
         lines=["Rewarded trials: RPE = 1 − Q", "Unrewarded trials: RPE = −Q"],
         notes="Plan Fig 6a."),
    dict(title="NE after the choice is larger the less reward was expected",
         fig="m2.png", todo="Choice-aligned NE in six RPE groups, and NE before the cue per group",
         lines=["In rewarded and in unrewarded trials", "NE before the cue is the same in every group"],
         notes="10 sites, 9 mice; to be redrawn with mice as the unit. Plan Fig 6b."),
    dict(title="Licking falls with RPE; motion energy after the outcome does not change with it",
         todo="Lick rate and motion energy in the same six RPE groups, choice-aligned",
         lines=["Licks 0 to 2 s, slope on RPE: −1.57 rewarded (0 of 15 mice positive), −0.79 unrewarded",
                "ME after the outcome: +0.03 and +0.02 (not significant)"],
         notes="15 mice, 251 sessions, 111,805 trials. New traces (plan Fig 6c)."),
    dict(title="The movement model applied to trials with high and low RPE",
         todo="Choice-aligned NE for the highest and lowest RPE group: recorded, predicted from movement, remainder",
         notes="New panel (plan Fig 6d)."),
    dict(title="About a third of NE's RPE slope on rewarded trials goes with movement",
         fig=DECK + "slide21_rpe_slope_movement_controls.png",
         lines=["Rewarded: 0.29; 0.23 with movement covariates, 0.19 with the movement model, "
                "0.26 on trials matched for movement (9 of 9 mice each)",
                "Unrewarded: 0.11; 0.10, 0.06, 0.17",
                "Unrewarded with the level before the cue subtracted: 0.22; 0.02, 0.04, 0.09 (not detected)"],
         notes="9 mice, 105 sessions, 47,233 trials; matching keeps 80 % of trials. Plan Fig 6e."),
    dict(title="On rewarded trials NE's RPE slope begins after the outcome",
         fig=DECK + "slide22_rpe_slope_timecourse_rt03.png",
         lines=["Slope 0.2 to 0 s before the outcome:", "+0.39 on all trials (9 of 9 mice)",
                "+0.01 on trials with reaction time above 0.3 s"],
         notes="All: 111,805 trials; RT > 0.3 s: 15,898 trials (14 %), 246 sessions. Plan Fig 6f."),
    dict(title="DA in six RPE groups: an offset before the cue, one level after an omission",
         fig="m3.png", todo="Choice-aligned DA in six RPE groups, as recorded and with the level before the cue subtracted",
         lines=["Before the cue DA is higher with higher expected reward: +0.33 z (rewarded), +0.38 z (unrewarded)",
                "After an omission every group reaches −0.57 to −0.60 z",
                "With the level before the cue subtracted, the omission dip looks graded"],
         notes="24 sites, 15 mice. Plan Fig 7a-b."),
    dict(title="The offset before the cue is the trace of past rewards",
         todo="DA before the cue per RPE group, with the level predicted from past rewards",
         notes="New panel (plan Fig 7c)."),
    dict(title="On unrewarded trials DA's RPE slope changes sign with the baseline",
         fig=DECK + "slide31_tail_removed_rpe_slopes.png",
         lines=["DA as recorded: −0.245. Past-reward trace subtracted: +0.172 (13 of 15 mice). "
                "Level before the cue subtracted: +0.275 (15 of 15)",
                "Motion energy does the same: +0.004, +0.158, +0.209",
                "Rewarded trials: no slope detected for DA with any baseline"],
         notes="110,461 trials, 251 sessions; DA 15 mice, NE 9, ME 15. Plan Fig 7d."),
    dict(title="Does the omission dip stop at a floor?",
         todo="Lowest DA after an omission against the level DA started from, per mouse",
         lines=["A floor: the lowest level is the same wherever DA started",
                "A graded response: the size of the drop is the same wherever DA started"],
         notes="New analysis (plan section 3, gap 3)."),
    dict(title="Summary: RPE at the outcome", bullets=[
        "NE is graded by RPE within rewarded trials in 9 of 9 mice, with every movement method",
        "Movement accounts for about a third of that slope (0.29 to between 0.19 and 0.26)",
        "On rewarded trials DA shows no grading by RPE with any baseline",
        "On unrewarded trials the sign of DA's slope is set by the baseline",
        "Current reading, to be checked: after an omission DA falls to one level"]),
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
    for root in ([panels] if panels else []) + [STORED]:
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
    path = _find(s["fig"], panels) if s.get("fig") else None
    top, bottom, left, right = 1.5, 7.2, 0.6, 12.73
    aspect = None
    if path:
        with Image.open(path) as im:
            aspect = im.size[0] / im.size[1]
    side = bool(lines) and aspect is not None and aspect < 1.5        # tall figure: text beside it
    text_h = 0 if (side or not lines) else 0.32 * len(lines) + 0.25 + 0.3 * sum(len(l) > 105 for l in lines)
    fx, fy, fw, fh = left, top, (7.6 if side else right - left), bottom - top - text_h
    if path:
        w = min(fw, fh * aspect)
        h = w / aspect
        px = fx if side else fx + (fw - w) / 2
        slide.shapes.add_picture(path, Inches(px), Inches(fy), Inches(w), Inches(h))
        used_w, used_h = w, h
    else:
        used_w, used_h = fw, min(fh, 4.6)
        _todo(slide, s["todo"], fx, fy, used_w, used_h)
    if lines and side:
        _text(slide, lines, fx + used_w + 0.4, top + 0.3, right - (fx + used_w + 0.4), 4.5)
    elif lines:
        _text(slide, lines, left, fy + used_h + 0.15, right - left, text_h)
    if s.get("notes"):
        slide.notes_slide.notes_text_frame.text = s["notes"]
    return path is None


def build(template, out, panels=None):
    prs = Presentation(template)
    _drop_slides(prs)
    missing = []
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
        elif _figure_slide(prs, s, panels):
            missing.append(s["title"])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    prs.save(out)
    print(f"{len(SLIDES)} slides -> {out}")
    print(f"{len(missing)} slides with an empty box:")
    for m in missing:
        print("  ", m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True, help="PowerPoint file whose theme and layouts are used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--panels", default=None, help="folder of redrawn panels, looked up before the stored figures")
    a = ap.parse_args()
    build(a.template, a.out, a.panels)
