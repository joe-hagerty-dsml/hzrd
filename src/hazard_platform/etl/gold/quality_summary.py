"""Quality summary table builder.

Converts QualityReport objects into a structured table for the
source_quality_summary gold table.
"""

from __future__ import annotations

import datetime
import logging

import pandas as pd

from hazard_platform.quality.checks import QualityReport

logger = logging.getLogger(__name__)


class QualitySummaryBuilder:
    """Converts quality reports into a structured summary table."""

    def build(self, reports: list[QualityReport]) -> pd.DataFrame:
        """Build a quality summary DataFrame from QualityReport objects.

        Args:
            reports: List of QualityReport instances from validation runs.

        Returns:
            DataFrame matching the source_quality_summary schema.
        """
        records = []
        now = datetime.datetime.now()

        for report in reports:
            for result in report.results:
                records.append({
                    "table_name": report.table_name,
                    "layer": report.layer,
                    "check_name": result.check_name,
                    "passed": result.passed,
                    "message": result.message,
                    "row_count": report.row_count,
                    "check_timestamp": now,
                })

        logger.info("Built quality summary: %d check results from %d reports", len(records), len(reports))
        return pd.DataFrame(records)
