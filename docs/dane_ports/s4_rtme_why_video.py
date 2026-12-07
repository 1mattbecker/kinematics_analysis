"""S-4 rt_me investigation, step 3: what the bottom camera shows around the go cue.

For a few sessions, cuts frame-exact clips (-0.2 .. +0.4 s from the go cue) from the public S3 MP4
with the library's ``video_clips.cut_clip``; the frame range comes from
``video_alignment.event_frame_ranges`` on the ME table's corrected per-frame ``harp_time`` (never by
seconds into the MP4). Go cue on the Harp clock = ``goCue_start_time_raw`` of the trial.

Per trial it draws frames before and after the cue and at the choice lick, mean |frame difference| maps
for three windows (pre-cue, 10-40 ms, 40 ms - choice), and the clip's own mean |frame difference| next
to the table's ``me_clean`` (alignment check: the best frame shift should be 0).

Decoding uses the ffmpeg binary (no PyAV in this image). Clips are kept under
``/root/capsule/scratch/dane/s4/rtme_why/clips/`` for viewing.

Run: ``python docs/dane_ports/s4_rtme_why_video.py`` (~5 min, needs public S3).
"""
from __future__ import annotations

import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from aind_dynamic_foraging_behavior_video_analysis import video_alignment as va  # noqa: E402
from aind_dynamic_foraging_behavior_video_analysis import video_clips as vc  # noqa: E402

ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
DATA = "/root/capsule/data/DANE_bilateral"
CACHE = "/root/capsule/scratch/dane/s4/rtme_why/cache"
FIG = "/root/capsule/scratch/dane/s4/rtme_why"
CLIPS = f"{FIG}/clips"
OPEN_DATA_URL = "https://aind-open-data.s3.us-west-2.amazonaws.com"   # as cue_me_maps.video_url
CO_DATA_ROOT = "/root/capsule/data/"
BEFORE, AFTER = 0.2, 0.4
SESSIONS = ["809491_2025-10-28", "815334_2025-10-24", "818586_2026-01-20", "800886_2025-09-05"]
N_EACH = 3
rng = np.random.default_rng(1)


def video_url(row):
    return f"{OPEN_DATA_URL}/{row['source_video'][len(CO_DATA_ROOT):]}"


def decode_gray(path):
    w, h = map(int, subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip().split(","))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def main():
    os.makedirs(CLIPS, exist_ok=True)
    index = pd.read_csv(f"{ME_ROOT}/index.csv")
    index["ses_idx"] = index["session"].str.split("_").str[1:3].str.join("_")
    summary = []
    for ses in SESSIONS:
        row = index[(index.ses_idx == ses) & (index.camera == "BottomCamera")].iloc[0]
        url = video_url(row)
        tab = pd.read_parquet(f"{ME_ROOT}/{row['session']}/BottomCamera.parquet", columns=["harp_time", "me_clean"])
        harp, me_tab = tab.harp_time.to_numpy(), tab.me_clean.to_numpy()
        tr = pd.read_parquet(f"{DATA}/{ses.split('_')[0]}/{ses}/df_trials.parquet",
                             columns=["trial", "goCue_start_time_raw", "goCue_start_time_in_session"])
        d = np.load(f"{CACHE}/{ses}.npz")
        t = pd.DataFrame(dict(trial=d["trial"], kept=d["kept"], rt=d["rt"], go_cue=d["go_cue"]))
        on = d["onsets"]
        i = np.searchsorted(on, t.go_cue.to_numpy())
        first = np.where(i < len(on), on[np.minimum(i, len(on) - 1)], np.inf) - t.go_cue.to_numpy()
        t["has_onset"] = first <= t.rt.to_numpy()
        t = t.merge(tr, on="trial")
        pool = t[t.kept & t.rt.between(0.12, 0.3)]
        picks = []
        for flag in (True, False):
            g = pool[pool.has_onset == flag]
            if len(g):
                picks.append(g.sample(min(N_EACH, len(g)), random_state=int(rng.integers(1e9))))
        picks = pd.concat(picks).sort_values("trial")
        ranges = va.event_frame_ranges(picks.goCue_start_time_raw.to_numpy(), harp, BEFORE, AFTER)
        nrow = len(picks)
        trials_data = []
        for (_, p), (_, fr) in zip(picks.iterrows(), ranges.iterrows()):
            s0, n = int(fr.start_frame), int(fr.n_frames)
            out = f"{CLIPS}/{ses}_t{int(p.trial):04d}_f{s0:08d}.mp4"
            if not os.path.exists(out):
                vc.cut_clip(url, s0, n, out)
            v = decode_gray(out).astype(np.int16)
            tf = harp[s0:s0 + len(v)] - p.goCue_start_time_raw           # s from cue, per frame
            diff = np.abs(np.diff(v, axis=0)).astype(np.float32)          # diff k: frames k -> k+1
            tdiff = tf[1:]
            clip_me = diff.mean(axis=(1, 2))
            tab_me = me_tab[s0 + 1:s0 + len(v)]
            ok = np.isfinite(tab_me)
            shifts = list(range(-5, 6))
            cc = [np.corrcoef(np.roll(clip_me, k)[ok][6:-6], tab_me[ok][6:-6])[0, 1] for k in shifts]
            summary.append(dict(ses=ses, trial=int(p.trial), has_onset=bool(p.has_onset), rt=p.rt,
                                n_frames=len(v), best_shift=shifts[int(np.nanargmax(cc))], r0=cc[5]))
            frames = [v[int(np.argmin(np.abs(tf - x)))] for x in (-0.05, 0.0, 0.02, 0.06, p.rt - 0.03, p.rt)]
            maps = [diff[(tdiff >= a0) & (tdiff < a1)].mean(0) for a0, a1 in ((-0.2, 0.0), (0.01, 0.04), (0.04, p.rt))]
            trials_data.append((p, frames, maps, tdiff, clip_me))
        vmax = np.percentile(np.concatenate([np.ravel(m) for _, _, ms, _, _ in trials_data for m in ms]), 99.5)
        fig, ax = plt.subplots(nrow, 10, figsize=(20, 2.0 * nrow), gridspec_kw=dict(width_ratios=[1] * 9 + [1.6]))
        flabels = ["-50 ms", "cue", "+20 ms", "+60 ms", "lick -30 ms", "choice lick"]
        wlabels = ["|diff| -0.2..0 s", "|diff| 10-40 ms", "|diff| 40 ms..lick"]
        ymax = max(np.nanmax(c) for *_, c in trials_data)
        for r, (p, frames, maps, tdiff, clip_me) in enumerate(trials_data):
            for c, (f, lab) in enumerate(zip(frames, flabels)):
                ax[r, c].imshow(f, cmap="gray", vmin=0, vmax=255)
                ax[r, c].set_title(lab, fontsize=7)
            for c, (m, lab) in enumerate(zip(maps, wlabels)):
                ax[r, 6 + c].imshow(m, cmap="magma", vmin=0, vmax=vmax)
                ax[r, 6 + c].set_title(lab, fontsize=7)
            ax[r, 0].set_ylabel(f"t{int(p.trial)} RT {p.rt:.2f}\n{'onset' if p.has_onset else 'no onset'}", fontsize=7)
            for a in ax[r, :9]:
                a.set_xticks([]); a.set_yticks([])
            a = ax[r, 9]
            a.plot(tdiff, clip_me, color="#333333", lw=.7)
            a.axvline(0, color="#999999", lw=1); a.axvline(p.rt, color="#0072B2", lw=1)
            a.set_ylim(0, ymax * 1.05); a.set_xlim(-0.2, 0.4); a.tick_params(labelsize=6)
            a.set_title("clip mean |diff| (grey: cue, blue: lick)", fontsize=7)
        fig.suptitle(f"{ses} bottom camera: frames and mean |frame difference| (one color scale per session)", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{FIG}/fig6_video_{ses}.png")
        plt.close(fig)
        print(ses, "done", len(picks))
    S = pd.DataFrame(summary)
    print(S.to_string(index=False))
    S.to_csv(f"{FIG}/video_alignment_check.csv", index=False)


if __name__ == "__main__":
    main()
