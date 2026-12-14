"""Readable labels for animation frames, from the animated coordinate."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def frame_label(value: Any) -> str:
    """One coordinate value as a label: datetimes read "2026-12-14 12:00"
    (the time dropped at midnight), timedeltas "+6 h", anything else its
    plain value."""
    scalar = np.asarray(value)[()]
    if isinstance(scalar, np.datetime64):
        ts = pd.Timestamp(scalar)
        return ts.strftime("%Y-%m-%d %H:%M" if (ts.hour or ts.minute) else "%Y-%m-%d")
    if isinstance(scalar, np.timedelta64):
        return f"+{float(scalar / np.timedelta64(1, 'h')):g} h"
    return str(value)


def frame_labels(values: Sequence[Any] | np.ndarray,
                 labels: str | Sequence[str] | None = None) -> list[str]:
    """Labels for every frame: the default per :func:`frame_label`, a strftime
    format applied to datetime values, or an explicit list of strings."""
    if labels is None:
        return [frame_label(v) for v in values]
    if isinstance(labels, str):
        # cftime dates (non-standard calendars) format themselves.
        return [v.strftime(labels) if hasattr(v, "strftime") else pd.Timestamp(v).strftime(labels)
                for v in values]
    out = [str(x) for x in labels]
    if len(out) != len(values):
        raise ValueError(f"got {len(out)} labels for {len(values)} frames")
    return out
