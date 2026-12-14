"""
make_transient_reel.py — video reel of large DA / NE transients between trials, with ME, DA and NE.

Reverse correlation from photometry back to video: for each event picked by
``code/dane/analysis/iti_transient_events.py`` (``clips.csv``: DA + NE, DA only, NE only and
control, 2 per mouse per category), cuts the bottom and side camera videos over the event's clip
window and plays them in real time above three running traces (bottom-camera ME, DA, NE, from
``clip_traces.npz``). Each trace is drawn faint over the whole window and fills in as the clip plays;
the dotted line is the transient peak, green ticks are licks. One y scale per trace for the whole
reel, so clips compare. Clips end 0.5 s before the next go cue and start no earlier than the end
of the previous trial, so their length varies (3-6 s).

Timing is ``make_me_example_clip.py``'s: session time (s from the first go cue) + the first go
cue's Harp time -> frame index on the ME table's corrected ``harp_time``
(``video_alignment.behavior_time_to_frame_index``) -> frame-exact cut (``video_clips.cut_clip``).
Each camera is checked first (``make_me_example_clip.check_alignment``: ME recomputed from 2 s of
frames at the last go cue before the event must match ``me_clean`` at offset 0); a clip that fails
is skipped and reported.

Needs no PyAV: frames are decoded and encoded by ffmpeg (>= 5.1) through pipes.

Usage (from ``code/``)::

    python make_transient_reel.py --clips 0               # one test clip
    python make_transient_reel.py                          # every clip, then the reel
    python make_transient_reel.py --concat-only            # the reel from clips already cut
"""

import argparse
import os
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from aind_dynamic_foraging_behavior_video_analysis import video_alignment as va  # noqa: E402
from aind_dynamic_foraging_behavior_video_analysis.video_clips import cut_clip  # noqa: E402
from aind_video_utils import read_mp4_frame_index  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import cue_me_maps as cmm  # noqa: E402  # video_url
from make_me_example_clip import check_alignment  # noqa: E402

FONT = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
FONT_BOLD = FONT.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
CAM_W, CAM_H = 720, 540
HEADER_H, STRIP_H = 64, 400
CLIP_PRE_S, CLIP_POST_S = 3.0, 3.0     # x axis of the strip, s from the peak (as the event table)
# colours as code/dane/shared/style.py (DA latNAcc, NE PL); ME dark grey; licks bluish green
SIG_COLOUR = {"me": "#404040", "da": "#1f4e9c", "ne": "#d95f02"}
SIG_LABEL = {"me": "ME bottom camera\n(SD above floor)", "da": "DA, NAc dLight\n(z)",
             "ne": "NE, PL LC axons\n(z)"}
LICK_COLOUR = "#009E73"
CAT = {  # label, banner colour, title-card text
    "both": ("DA + NE", (122, 79, 160),
             "DA ≥ 3 z and NE ≥ 3 z, peaks within ±0.5 s"),
    "da_only": ("DA only", (31, 78, 156),
                "DA ≥ 3 z, no NE peak ≥ 1 z within ±1 s"),
    "ne_only": ("NE only", (217, 95, 2),
                "NE ≥ 3 z, no DA peak ≥ 1 z within ±1 s"),
    "control": ("Control", (110, 110, 110),
                "ITI times with no DA or NE peak ≥ 1 z within ±1 s"),
}


def ffmpeg_writer(path, w, h, fps):
    """ffmpeg process reading raw RGB frames on stdin and writing H.264."""
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", "-r", f"{fps:g}", str(path)], stdin=subprocess.PIPE)


def ffmpeg_frames(path, step):
    """Every ``step``-th frame of a clip as RGB arrays (CAM_H, CAM_W, 3), in order."""
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=not(mod(n\\,{step}))",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)
    size = CAM_W * CAM_H * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(CAM_H, CAM_W, 3)
    proc.wait()


def y_limits(traces, n_clips):
    """One y range per signal over every clip of the reel."""
    lim = {}
    for s in ("me", "da", "ne"):
        v = np.concatenate([traces[f"{k}_{s}"] for k in range(n_clips) if f"{k}_{s}" in traces])
        v = v[np.isfinite(v)]
        lo = 0.0 if s == "me" else np.percentile(v, 0.5)
        hi = np.percentile(v, 99.7)
        pad = 0.08 * (hi - lo)
        lim[s] = (lo - (0 if s == "me" else pad), hi + pad)
    return lim


def strip_images(clip, tr, lim, width):
    """The trace strip twice (faint whole window, full colour) and the pixel x of each time.

    Returns ``(faint, full, x_of)``; ``x_of(t)`` maps s-from-peak to pixel x.
    """
    t_rel = tr["t"] - clip["t"]
    licks = tr["licks"] - clip["t"]
    out = []
    for faint in (True, False):
        dpi = 100
        fig = plt.figure(figsize=(width / dpi, STRIP_H / dpi), dpi=dpi)
        axes = [fig.add_axes([0.11, 0.70 - 0.29 * j, 0.86, 0.25]) for j in range(3)]
        for ax, s in zip(axes, ("me", "da", "ne")):
            ax.plot(t_rel, tr[s], color=SIG_COLOUR[s], lw=2.0, alpha=0.22 if faint else 1.0)
            ax.set_xlim(-CLIP_PRE_S, CLIP_POST_S)
            ax.set_ylim(*lim[s])
            ax.axvspan(-CLIP_PRE_S, clip["clip_start"] - clip["t"], color="0.93", lw=0)
            ax.axvspan(clip["clip_end"] - clip["t"], CLIP_POST_S, color="0.93", lw=0)
            for name, peak in (("t_da", "da"), ("t_ne", "ne")):
                if np.isfinite(clip.get(name, np.nan)):
                    ax.axvline(clip[name] - clip["t"], color=SIG_COLOUR[peak], ls=":", lw=1.2)
            if s == "me" and len(licks):
                y = lim[s][1]
                ax.plot(licks, np.full(len(licks), y - 0.06 * (y - lim[s][0])), "|", color=LICK_COLOUR,
                        ms=10, mew=2)
            ax.set_ylabel(SIG_LABEL[s], fontsize=10, color=SIG_COLOUR[s], rotation=0, ha="right", va="center")
            ax.tick_params(labelsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if s != "ne":
                ax.set_xticklabels([])
        axes[-1].set_xlabel("time from transient peak (s)", fontsize=10)
        fig.canvas.draw()
        out.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        trans = axes[0].transData
        x_of = (lambda t, trans=trans: trans.transform((t, 0))[0])
        y_top = STRIP_H - trans.transform((0, lim["me"][1]))[1]
        y_bot = STRIP_H - axes[-1].transData.transform((0, lim["ne"][0]))[1]
        plt.close(fig)
    return out[0], out[1], x_of, (y_top, y_bot)


def session_clock(session, data_dir):
    """Harp time of session time 0 (the first go cue), and the go cue times (session s)."""
    subj = session.split("_")[0]
    trials = pd.read_parquet(os.path.join(data_dir, subj, session, "df_trials.parquet"),
                             columns=["goCue_start_time_raw", "goCue_start_time_in_session"])
    off = (trials["goCue_start_time_raw"] - trials["goCue_start_time_in_session"]).median()
    return float(off), np.sort(trials["goCue_start_time_in_session"].dropna().to_numpy(float))


def make_clip(k, clip, tr, lim, index_rows, args, work, fonts):
    """Cut, check and compose clip ``k``; returns the output path or raises."""
    off, cues = session_clock(clip["session"], args.data_dir)
    raw = index_rows.iloc[0]["session"]
    cams = [c for c in ("BottomCamera", "SideCameraRight") if c in set(index_rows["camera"])]
    prev_cue = cues[cues < clip["t"]].max()
    cuts, harp_rows = {}, {}
    for cam in cams:
        r = index_rows[index_rows["camera"] == cam].iloc[0]
        table = pd.read_parquet(os.path.join(args.me_root, raw, f"{cam}.parquet"),
                                columns=["harp_time", "me_clean"])
        harp = table["harp_time"].to_numpy()
        url = cmm.video_url(r)
        mp4_index = read_mp4_frame_index(url)
        check_frame = int(va.behavior_time_to_frame_index(prev_cue - 0.2 + off, harp))
        offset, rmax, rnext = check_alignment(url, check_frame, table["me_clean"].to_numpy(),
                                              index=mp4_index)
        print(f"  {cam}: ME check at the go cue {clip['t'] - prev_cue:.1f} s before: offset {offset} "
              f"(r = {rmax:.3f}, next {rnext:.3f})")
        if offset != 0:
            if cam == "BottomCamera":
                raise RuntimeError(f"{cam} is {offset} frames off the ME table")
            print(f"  {cam} left out of clip {k}")
            continue
        i0, i1 = va.behavior_time_to_frame_index(np.array([clip["clip_start"], clip["clip_end"]]) + off, harp)
        out = os.path.join(work, f"{k}_{cam}.mp4")
        cut_clip(url, int(i0), int(i1 - i0), out, index=mp4_index)
        cuts[cam], harp_rows[cam] = out, harp[np.arange(i0, i1, args.step)] - off - clip["t"]
    cams = list(cuts)

    w = 2 * CAM_W
    h = HEADER_H + CAM_H + STRIP_H
    faint, full, x_of, (y_top, y_bot) = strip_images(clip, tr, lim, w)
    label, colour, _ = CAT[clip["cat"]]
    licks_rel = tr["licks"] - clip["t"]
    proms = "   ".join(f"{s.upper()} {clip[f'prom_{s}']:.1f} z" for s in ("da", "ne")
                       if np.isfinite(clip.get(f"prom_{s}", np.nan)))
    info = (f"mouse {clip['subject']}   {clip['session']}   session t = {clip['t']:.1f} s   {proms}   "
            f"{clip['since_end']:.1f} s after trial end, {clip['until_cue']:.1f} s before go cue")
    out_path = os.path.join(args.out_dir, "clips", f"clip_{k:03d}_{clip['cat']}_{clip['subject']}.mp4")
    writer = ffmpeg_writer(out_path, w, h, args.fps)
    times = harp_rows["BottomCamera"]
    streams = [ffmpeg_frames(cuts[c], args.step) for c in cams]
    for n, frames in enumerate(zip(*streams)):
        t_rel = times[min(n, len(times) - 1)]
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        for j, fr in enumerate(frames):
            canvas.paste(Image.fromarray(fr), (CAM_W * j, HEADER_H))
        cx = int(round(x_of(t_rel)))
        strip = faint.copy()
        strip[:, :cx] = full[:, :cx]
        canvas.paste(Image.fromarray(strip), (0, HEADER_H + CAM_H))
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, w, HEADER_H], fill=colour)
        d.text((14, 8), label, fill=(255, 255, 255), font=fonts["big"])
        d.text((14 + d.textlength(label, font=fonts["big"]) + 24, 8), f"t = {t_rel:+.2f} s",
               fill=(255, 255, 255), font=fonts["big"])
        d.text((14, 40), info, fill=(255, 255, 255), font=fonts["small"])
        if np.any((t_rel >= licks_rel) & (t_rel < licks_rel + 0.1)):
            tw = d.textlength("LICK", font=fonts["big"])
            d.rectangle([w - tw - 30, 8, w - 10, 40], fill=tuple(int(LICK_COLOUR[i:i + 2], 16) for i in (1, 3, 5)))
            d.text((w - tw - 20, 8), "LICK", fill=(255, 255, 255), font=fonts["big"])
        for j, cam in enumerate(cams):
            name = "bottom camera" if cam == "BottomCamera" else "side camera"
            d.rectangle([CAM_W * j + 4, HEADER_H + 4, CAM_W * j + 16 + d.textlength(name, font=fonts["small"]),
                         HEADER_H + 26], fill=(0, 0, 0))
            d.text((CAM_W * j + 10, HEADER_H + 6), name, fill=(255, 255, 255), font=fonts["small"])
        d.line([(cx, HEADER_H + CAM_H + y_top), (cx, HEADER_H + CAM_H + y_bot)], fill=(200, 0, 0), width=2)
        writer.stdin.write(np.asarray(canvas).tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError(f"ffmpeg failed writing {out_path}")
    return out_path


def title_card(path, lines, seconds, fps, w, h, fonts, colour=(40, 40, 40)):
    """A still card: first line large, the rest small."""
    img = Image.new("RGB", (w, h), colour)
    d = ImageDraw.Draw(img)
    y = h // 2 - 40 * len(lines)
    for i, line in enumerate(lines):
        f = fonts["title"] if i == 0 else fonts["card"]
        d.text(((w - d.textlength(line, font=f)) / 2, y), line, fill=(255, 255, 255), font=f)
        y += 90 if i == 0 else 44
    writer = ffmpeg_writer(path, w, h, fps)
    frame = np.asarray(img).tobytes()
    for _ in range(int(seconds * fps)):
        writer.stdin.write(frame)
    writer.stdin.close()
    writer.wait()


def build_reel(clips, done, args, fonts):
    """Intro, one card per category, the category's clips by mouse; concatenated."""
    w, h = 2 * CAM_W, HEADER_H + CAM_H + STRIP_H
    parts = []
    intro = os.path.join(args.out_dir, "clips", "card_intro.mp4")
    title_card(intro, ["DA and NE transients between trials",
                       "Large peaks (≥ 3 z prominence) of NAc DA (dLight) and PL LC-axon NE (GCaMP),",
                       "≥ 2 s after a trial ends and ≥ 0.5 s before the next go cue; 2 random events per mouse,",
                       f"{clips['subject'].nunique()} mice, {clips['session'].nunique()} sessions. "
                       "Real time, bottom and side cameras.",
                       "Traces fill in as the clip plays; dotted lines: transient peaks; green ticks: licks.",
                       "Grey: outside the clip (previous trial / next go cue)."],
               args.card_s * 2, args.fps, w, h, fonts)
    parts.append(intro)
    for cat in CAT:
        g = clips[clips["cat"] == cat]
        card = os.path.join(args.out_dir, "clips", f"card_{cat}.mp4")
        title_card(card, [CAT[cat][0], CAT[cat][2], f"{len(g)} clips"], args.card_s, args.fps, w, h,
                   fonts, colour=CAT[cat][1])
        parts.append(card)
        parts += [done[k] for k in g.index if k in done]
    lst = os.path.join(args.out_dir, "clips", "concat.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
    reel = os.path.join(args.out_dir, "iti_transient_reel.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    reel], check=True)
    print("wrote", reel)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--events-dir", default="/root/capsule/scratch/dane/iti_reel",
                   help="clips.csv and clip_traces.npz from iti_transient_events")
    p.add_argument("--data-dir", default="/root/capsule/data/DANE_bilateral")
    p.add_argument("--me-root", default="/data/fip_motion_energy_aligned")
    p.add_argument("--out-dir", default="/root/capsule/scratch/dane/iti_reel")
    p.add_argument("--clips", type=int, nargs="*", default=None, help="clip numbers (default: all)")
    p.add_argument("--step", type=int, default=10, help="keep every step-th 500 Hz frame (10 = 50 fps)")
    p.add_argument("--fps", type=float, default=50.0, help="output frame rate (50 with step 10: real time)")
    p.add_argument("--card-s", type=float, default=3.0)
    p.add_argument("--concat-only", action="store_true")
    args = p.parse_args()

    clips = pd.read_csv(os.path.join(args.events_dir, "clips.csv"), index_col="clip")
    clips["subject"] = clips["subject"].astype(str)
    traces = dict(np.load(os.path.join(args.events_dir, "clip_traces.npz")))
    lim = y_limits(traces, len(clips))
    index = pd.read_csv(os.path.join(args.me_root, "index.csv"))
    index["ses_idx"] = index["session"].str.split("_").str[1:3].str.join("_")
    index = index[index["status"] == "ok"]
    fonts = {"big": ImageFont.truetype(FONT_BOLD, 26), "small": ImageFont.truetype(FONT, 16),
             "title": ImageFont.truetype(FONT_BOLD, 60), "card": ImageFont.truetype(FONT, 30)}
    os.makedirs(os.path.join(args.out_dir, "clips"), exist_ok=True)
    work = tempfile.mkdtemp(prefix="reel_")

    done, failed = {}, {}
    todo = clips.index if args.clips is None else args.clips
    for k in todo:
        path = os.path.join(args.out_dir, "clips", f"clip_{k:03d}_{clips.loc[k, 'cat']}_{clips.loc[k, 'subject']}.mp4")
        if args.concat_only or (args.clips is None and os.path.exists(path)):
            if os.path.exists(path):
                done[k] = path
            continue
        c = clips.loc[k]
        print(f"clip {k}: {c['cat']} {c['session']} t = {c['t']:.2f}")
        tr = {s: traces[f"{k}_{s}"] for s in ("t", "da", "ne", "me", "licks")}
        try:
            done[k] = make_clip(k, c, tr, lim, index[index["ses_idx"] == c["session"]], args, work, fonts)
        except Exception as e:  # reported, and the clip left out of the reel
            failed[k] = repr(e)
            print(f"  FAILED: {e!r}")
        for f in os.listdir(work):
            os.remove(os.path.join(work, f))
    if failed:
        pd.Series(failed, name="error").to_csv(os.path.join(args.out_dir, "failed_clips.csv"), index_label="clip")
        print(f"{len(failed)} clips failed: {sorted(failed)}")
    if args.clips is None:
        build_reel(clips, done, args, fonts)


if __name__ == "__main__":
    main()
