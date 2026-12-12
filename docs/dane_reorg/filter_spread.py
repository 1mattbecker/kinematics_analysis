"""How far the FIP pipeline's 3 Hz zero-phase low-pass spreads a response backwards in time.

The same filter as stage 1's simulation (``analysis/signals_overview_supp.filter_timing``): a 2nd-order
Butterworth at 3 Hz, applied forwards and backwards (``scipy.signal.filtfilt``), simulated at 1 kHz.

Two test signals, each starting at t = 0:
- a step: where the filtered trace first reaches 10 % and 50 % of its final value;
- a brief event (a 1 ms impulse): where the filtered trace first reaches 50 %, 10 % and 1 % of its peak.

Run: ``/opt/conda/bin/python docs/dane_reorg/filter_spread.py`` (no data needed). Prints times in ms
relative to the event; negative = before it.
"""
import numpy as np
import scipy.signal as sps

FS = 1000.0          # simulation rate, Hz
FILTER_HZ = 3.0      # the pipeline's low-pass cutoff
ORDER = 2

t = np.arange(-2.0, 3.0, 1 / FS)
b, a = sps.butter(ORDER, FILTER_HZ, fs=FS)


def first_crossing_ms(y, level):
    """Time (ms) of the first sample at or above ``level``."""
    return t[np.flatnonzero(y >= level)[0]] * 1e3


step = (t >= 0).astype(float)
y_step = sps.filtfilt(b, a, step)
print("step: 10 % point {:+.0f} ms, 50 % point {:+.0f} ms".format(
    first_crossing_ms(y_step, 0.1), first_crossing_ms(y_step, 0.5)))

impulse = np.zeros_like(t)
impulse[np.argmin(np.abs(t))] = 1.0
y_imp = sps.filtfilt(b, a, impulse)
peak = y_imp.max()
print("brief event: peak at {:+.0f} ms".format(t[np.argmax(y_imp)] * 1e3))
for frac in (0.5, 0.1, 0.01):
    print("brief event: {:>4.0f} % of peak first reached at {:+.0f} ms".format(
        frac * 100, first_crossing_ms(y_imp, frac * peak)))
