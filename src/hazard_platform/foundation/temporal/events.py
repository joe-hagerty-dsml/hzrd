"""Event segmentation over a 1-D series (pure numpy).

An event is a contiguous run of samples where ``x > threshold``. A short
``gap_tolerance`` of below-threshold samples may be permitted inside the
run before it terminates.

For each event the spec requires:

- start / end indices
- duration
- maximum and cumulative intensity
- antecedent state (mean of the ``antecedent_window`` samples before start)
- recovery period (samples until the next event start, or until end of series)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Event:
    """One detected event."""

    event_id: int
    start_idx: int
    end_idx: int
    duration: int
    max_intensity: float
    cumulative_intensity: float
    antecedent_state: float
    recovery_period: int


def segment_events(
    x: np.ndarray,
    threshold: float,
    *,
    gap_tolerance: int = 0,
    antecedent_window: int = 7,
) -> list[Event]:
    """Return the list of events detected in ``x``.

    Args:
        x: Input series (NaN treated as below threshold).
        threshold: Event-defining threshold; samples ``> threshold`` are in.
        gap_tolerance: Number of consecutive below-threshold samples that
            do not break a run. ``0`` means strict contiguity.
        antecedent_window: Window size for the antecedent_state mean.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        return []

    above = (arr > threshold) & ~np.isnan(arr)
    events: list[Event] = []
    i = 0
    next_id = 1
    while i < n:
        if not above[i]:
            i += 1
            continue
        start = i
        last_above = i
        j = i + 1
        while j < n:
            if above[j]:
                last_above = j
                j += 1
            else:
                # Look ahead for gap_tolerance.
                gap = 0
                k = j
                while k < n and not above[k] and gap <= gap_tolerance:
                    gap += 1
                    k += 1
                if gap <= gap_tolerance and k < n and above[k]:
                    j = k
                    last_above = k
                    j += 1
                else:
                    break
        end = last_above
        segment = arr[start : end + 1]
        ant_lo = max(0, start - antecedent_window)
        antecedent_slice = arr[ant_lo:start]
        antecedent = (
            float(np.nanmean(antecedent_slice)) if antecedent_slice.size else float("nan")
        )
        events.append(
            Event(
                event_id=next_id,
                start_idx=int(start),
                end_idx=int(end),
                duration=int(end - start + 1),
                max_intensity=float(np.nanmax(segment)),
                cumulative_intensity=float(np.nansum(segment)),
                antecedent_state=antecedent,
                recovery_period=0,  # filled in below
            )
        )
        next_id += 1
        i = end + 1

    # Fill recovery_period: gap to next event start, or n - end - 1 for last.
    for idx, ev in enumerate(events):
        if idx + 1 < len(events):
            recovery = events[idx + 1].start_idx - ev.end_idx - 1
        else:
            recovery = n - ev.end_idx - 1
        events[idx] = Event(
            event_id=ev.event_id,
            start_idx=ev.start_idx,
            end_idx=ev.end_idx,
            duration=ev.duration,
            max_intensity=ev.max_intensity,
            cumulative_intensity=ev.cumulative_intensity,
            antecedent_state=ev.antecedent_state,
            recovery_period=int(recovery),
        )
    return events
