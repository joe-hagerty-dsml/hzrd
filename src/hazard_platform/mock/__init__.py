"""Mock data generators for synthetic environmental datasets."""

from hazard_platform.mock.coast import generate_mock_coast
from hazard_platform.mock.landcover import generate_mock_landcover
from hazard_platform.mock.marine import generate_mock_marine
from hazard_platform.mock.soils import generate_mock_soils
from hazard_platform.mock.terrain import generate_mock_terrain
from hazard_platform.mock.wind import generate_mock_wind

__all__ = [
    "generate_mock_coast",
    "generate_mock_landcover",
    "generate_mock_marine",
    "generate_mock_soils",
    "generate_mock_terrain",
    "generate_mock_wind",
]
