"""Unit tests for foundation/soil_state/kernels.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.soil_state import kernels


@pytest.mark.unit
class TestStorageCapacity:
    def test_negative_clipped(self) -> None:
        out = kernels.storage_capacity(np.array([-10.0, 100.0]))
        assert out.tolist() == [0.0, 100.0]


@pytest.mark.unit
class TestDrainageLimitation:
    def test_well_drained_low(self) -> None:
        out = kernels.drainage_limitation(
            np.array(["well"]),
            permeability_mm_h=np.array([20.0]),
            restrictive_depth_cm=np.array([200.0]),
            drainage_class_to_limitation={"well": 0.0, "very_poorly": 1.0},
            drainage_limitation_default=0.5,
            permeability_scale_mm_h=10.0,
            restrictive_depth_scale_cm=100.0,
            permeability_weight=0.5,
            restrictive_weight=0.3,
        )
        # Permeability above scale -> perm_n=0; restrictive >= scale -> rest_n=0.
        # So result == base_weight * 0 = 0.
        assert out[0] == pytest.approx(0.0)

    def test_very_poorly_high(self) -> None:
        out = kernels.drainage_limitation(
            np.array(["very_poorly"]),
            permeability_mm_h=np.array([0.0]),
            restrictive_depth_cm=np.array([0.0]),
            drainage_class_to_limitation={"well": 0.0, "very_poorly": 1.0},
            drainage_limitation_default=0.5,
            permeability_scale_mm_h=10.0,
            restrictive_depth_scale_cm=100.0,
            permeability_weight=0.5,
            restrictive_weight=0.3,
        )
        # base_weight=0.2, base=1, perm=1, rest=1 => 0.2 + 0.5 + 0.3 = 1
        assert out[0] == pytest.approx(1.0)


@pytest.mark.unit
class TestRestrictiveLayerSupport:
    def test_shallow_high(self) -> None:
        out = kernels.restrictive_layer_support(
            np.array([10.0]), depth_scale_cm=100.0,
        )
        assert out[0] == pytest.approx(0.9)

    def test_deep_zero(self) -> None:
        out = kernels.restrictive_layer_support(
            np.array([200.0]), depth_scale_cm=100.0,
        )
        assert out[0] == 0.0


@pytest.mark.unit
class TestShrinkSwellSusceptibility:
    def test_below_threshold_zero(self) -> None:
        out = kernels.shrink_swell_susceptibility(
            np.array([0.10]), clay_threshold=0.20, clay_scale=0.50,
        )
        assert out[0] == 0.0

    def test_high_clay(self) -> None:
        out = kernels.shrink_swell_susceptibility(
            np.array([0.70]), clay_threshold=0.20, clay_scale=0.50,
        )
        # excess = 0.5, ss = 1.0
        assert out[0] == pytest.approx(1.0)


@pytest.mark.unit
class TestFrostSusceptibility:
    def test_silt_dominates(self) -> None:
        out_silty = kernels.frost_susceptibility(
            silt_fraction=np.array([0.7]),
            clay_fraction=np.array([0.0]),
            silt_weight=1.5, clay_weight=0.4,
        )
        out_clayey = kernels.frost_susceptibility(
            silt_fraction=np.array([0.0]),
            clay_fraction=np.array([0.7]),
            silt_weight=1.5, clay_weight=0.4,
        )
        assert out_silty[0] > out_clayey[0]


@pytest.mark.unit
class TestFrozenStateSupport:
    def test_subzero_wet_high(self) -> None:
        out = kernels.frozen_state_support(
            soil_temp_c=np.array([-10.0]),
            saturation=np.array([1.0]),
            temp_slope=1.0,
        )
        assert out[0] > 0.99

    def test_warm_zero(self) -> None:
        out = kernels.frozen_state_support(
            soil_temp_c=np.array([20.0]),
            saturation=np.array([1.0]),
            temp_slope=1.0,
        )
        assert out[0] < 0.01

    def test_dry_zero(self) -> None:
        out = kernels.frozen_state_support(
            soil_temp_c=np.array([-20.0]),
            saturation=np.array([0.0]),
            temp_slope=1.0,
        )
        assert out[0] == 0.0


@pytest.mark.unit
class TestMoistureCycleAmplitude:
    def test_basic_amplitude(self) -> None:
        sat = np.array([0.2, 0.4, 0.8, 0.5, 0.1])
        out = kernels.moisture_cycle_amplitude(sat, window=3)
        # window [0.2, 0.4, 0.8] -> 0.6
        assert out[2] == pytest.approx(0.6)
        # window [0.4, 0.8, 0.5] -> 0.4
        assert out[3] == pytest.approx(0.4)


@pytest.mark.unit
class TestFoundationInstabilitySupport:
    def test_high_when_all_unfavourable(self) -> None:
        out = kernels.foundation_instability_support(
            saturation=np.array([1.0]),
            drainage_limitation_arr=np.array([1.0]),
            shrink_swell_arr=np.array([1.0]),
            frost_susceptibility_arr=np.array([1.0]),
            groundwater_arr=np.array([1.0]),
            weight_saturation=0.30, weight_drainage=0.20,
            weight_shrink_swell=0.20, weight_frost=0.20,
            weight_groundwater=0.10, intercept=-0.5,
        )
        # z = 0.3+0.2+0.2+0.2+0.1 - 0.5 = 0.5 -> sigmoid > 0.5
        assert out[0] > 0.5

    def test_unit_interval(self) -> None:
        out = kernels.foundation_instability_support(
            saturation=np.array([0.5]),
            drainage_limitation_arr=np.array([0.5]),
            shrink_swell_arr=np.array([0.5]),
            frost_susceptibility_arr=np.array([0.5]),
            groundwater_arr=np.array([0.5]),
            weight_saturation=0.30, weight_drainage=0.20,
            weight_shrink_swell=0.20, weight_frost=0.20,
            weight_groundwater=0.10, intercept=-0.5,
        )
        assert 0.0 <= out[0] <= 1.0


@pytest.mark.unit
class TestUndergroundMoistureExposure:
    def test_high_when_wet(self) -> None:
        out = kernels.underground_moisture_exposure(
            saturation=np.array([1.0]),
            gw_proxy=np.array([1.0]),
            ponding_mm=np.array([20.0]),
            drainage_limitation_arr=np.array([1.0]),
        )
        assert out[0] > 0.9

    def test_low_when_dry(self) -> None:
        out = kernels.underground_moisture_exposure(
            saturation=np.array([0.0]),
            gw_proxy=np.array([0.0]),
            ponding_mm=np.array([0.0]),
            drainage_limitation_arr=np.array([0.0]),
        )
        assert out[0] < 0.2
