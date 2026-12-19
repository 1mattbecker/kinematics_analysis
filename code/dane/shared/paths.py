"""Where the stages read and write their caches and outputs (review fixes, 2026-12-19).

Every default output folder and cache path of the stages and shared loaders is built from :data:`SCRATCH`, so a
rerun can be sent elsewhere as a whole by one environment variable, leaving the stored outputs untouched::

    DANE_SCRATCH=/root/capsule/scratch/dane/review_fixes/rerun1 python -m analysis.encoding_model ...

``DANE_SCRATCH``     root of the stage outputs (``reorg/``), the S-4 trial table (``s4/trial_table``), M-9's record
                     cache (``m9/cache/records.pkl``) and the panel tables (``paper_panels/``; ``fig/paper_2026_12``
                     reads the same variable). Default ``/root/capsule/scratch/dane``.
``DANE_ISO_CACHE``   the Iso cache (``shared.iso``): per-session traces read from the NWBs on S3, before any grid,
                     so a rerun can read the stored one. Default ``<DANE_SCRATCH>/iso_cache``.

:data:`STORED_ROOT` is not redirected: it is the folder of stored outputs that the write guards protect.
"""
from __future__ import annotations

import os

__all__ = ["SCRATCH", "REORG", "TABLE_DIR", "RECORDS_PATH", "ISO_CACHE", "STORED_ROOT"]

SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")
#: the stage outputs
REORG = os.path.join(SCRATCH, "reorg")
#: the S-4 trial table (version 2)
TABLE_DIR = os.path.join(SCRATCH, "s4", "trial_table")
#: M-9's session records (258 sessions with bottom-camera ME), read by stages 4 and 6 and the panels
RECORDS_PATH = os.path.join(SCRATCH, "m9", "cache", "records.pkl")
#: the Iso cache
ISO_CACHE = os.environ.get("DANE_ISO_CACHE", os.path.join(SCRATCH, "iso_cache"))
#: the stored outputs (write guards); fixed, whatever DANE_SCRATCH says
STORED_ROOT = "/root/capsule/scratch/dane/reorg"
