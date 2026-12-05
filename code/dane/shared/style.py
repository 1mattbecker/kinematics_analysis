"""
Presentation layer for the DA/NE paper figures: colors, markers, palettes.

Dataset facts (which channels exist, how they map to regions, windows, thresholds) live in
:mod:`shared.config`; this module imports from there and adds only how things are drawn.

Convention: color = region family, marker = hemisphere (filled circle = L, hollow triangle
= R). Channel keys follow the trailing-underscore convention of ``config.REGION_MAP``; every
accessor here accepts either spelling and normalizes via ``config.style_key``.
"""

import seaborn as sns

from shared import config as cfg

__all__ = [
    "channel_style",
    "region_color",
    "channel_color",
    "marker_kw",
    "bin_colors",
    "RPE_PALETTE",
    "BASELINE_PALETTE",
    "UNIT_LINEWIDTH",
    "GROUP_LINEWIDTH",
]

#: color = region family, marker = hemisphere (filled circle = L, hollow triangle = R)
channel_style = {
    "latNAcc(L)-DA_": {"color": "#1f4e9c", "marker": "o", "filled": True},
    "latNAcc(R)-DA_": {"color": "#1f4e9c", "marker": "^", "filled": False},
    "medNAcc(R)-DA_": {"color": "#6fa8dc", "marker": "^", "filled": False},
    "PL(L)-LCAxonCa_": {"color": "#d95f02", "marker": "o", "filled": True},
    "PL(R)-LCAxonCa_": {"color": "#d95f02", "marker": "^", "filled": False},
}

# Fail at import, not at plot time, if a channel was added to (or dropped from) one side only.
_missing = set(cfg.REGION_MAP) ^ set(channel_style)
if _missing:
    raise KeyError(
        f"shared.style.channel_style and shared.config.REGION_MAP disagree on channels: "
        f"{sorted(_missing)}"
    )
del _missing

#: region-level colors (used when hemispheres are pooled); derived from the channel styles
region_color = {
    region: channel_style[ch]["color"] for ch, region in cfg.REGION_MAP.items()
}

#: palette for the RPE bins
RPE_PALETTE = "mako"

#: palette for the num_reward_past baseline bars
BASELINE_PALETTE = "vlag"

#: PSTH trace widths. Kept thin so that overlapping RPE bins stay distinguishable and the
#: SEM band, not the line, carries the visual weight. The group trace is only slightly
#: heavier than a per-unit trace. Analysis code can override per call via a ``linewidth`` argument.
UNIT_LINEWIDTH = 1.0
GROUP_LINEWIDTH = 1.3


def channel_color(channel):
    """Line color for a channel, accepting either spelling."""
    return channel_style[cfg.style_key(channel)]["color"]


def marker_kw(channel, ms=4):
    """``plot()`` kwargs for a channel: color, marker, and filled/hollow face.

    Use as ``ax.plot(..., **marker_kw(ch))``. Accepts either spelling.
    """
    s = channel_style[cfg.style_key(channel)]
    return dict(
        color=s["color"],
        marker=s["marker"],
        ms=ms,
        markeredgecolor=s["color"],
        markerfacecolor=s["color"] if s["filled"] else "white",
    )


def bin_colors(labels, palette=RPE_PALETTE):
    """Stable bin -> hex color map for the RPE bins.

    Build this **once** from ``df_trials['RPE-binned3'].cat.categories`` and reuse it across
    every figure, so a given bin is the same color everywhere.

    Passing the result as ``extra_colors`` is not optional: the upstream ``FIP_COLORS`` has
    no entry for this project's channel names, so without it ``fip_psth_inner_plot`` falls
    back to a *random* tab20 color per trace.
    """
    return dict(zip(labels, sns.color_palette(palette, len(labels)).as_hex()))
