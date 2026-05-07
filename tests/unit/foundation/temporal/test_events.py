"""Unit tests for foundation/temporal/events.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.temporal import events


@pytest.mark.unit
class TestSegmentEvents:
    def test_two_separate_events(self) -> None:
        x = np.array([0.0, 5.0, 6.0, 0.0, 0.0, 7.0, 8.0, 0.0])
        result = events.segment_events(x, threshold=2.0)
        assert len(result) == 2
        assert (result[0].start_idx, result[0].end_idx) == (1, 2)
        assert (result[1].start_idx, result[1].end_idx) == (5, 6)
        assert result[0].duration == 2
        assert result[0].max_intensity == pytest.approx(6.0)
        assert result[0].cumulative_intensity == pytest.approx(11.0)
        assert result[0].recovery_period == 2
        assert result[1].recovery_period == 1

    def test_no_events(self) -> None:
        out = events.segment_events(np.array([0.0, 1.0, 0.0]), threshold=10.0)
        assert out == []

    def test_gap_tolerance_merges(self) -> None:
        x = np.array([5.0, 6.0, 0.0, 7.0, 0.0, 0.0, 0.0])
        # gap_tolerance=1: short dip at idx 2 doesn't end the event
        result = events.segment_events(x, threshold=2.0, gap_tolerance=1)
        assert len(result) == 1
        assert (result[0].start_idx, result[0].end_idx) == (0, 3)

    def test_antecedent_uses_pre_event_window(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
        result = events.segment_events(
            x, threshold=5.0, antecedent_window=4,
        )
        assert len(result) == 1
        assert result[0].antecedent_state == pytest.approx(2.5)

    def test_empty_input(self) -> None:
        assert events.segment_events(np.array([]), threshold=0.0) == []
