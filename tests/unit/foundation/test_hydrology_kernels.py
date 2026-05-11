"""Unit tests for foundation/hydrology/kernels.py."""

from __future__ import annotations

import numpy as np
import pytest

from hazard_platform.foundation.hydrology import kernels


@pytest.mark.unit
class TestStorageCapacity:
    def test_negative_clipped(self) -> None:
        out = kernels.storage_capacity(np.array([-10.0, 100.0]))
        assert out.tolist() == [0.0, 100.0]


@pytest.mark.unit
class TestInfiltrationCapacityFromHsg:
    def test_lookup(self) -> None:
        out = kernels.infiltration_capacity_from_hsg(
            np.array(["A", "B", "C", "D", "X"]),
            hsg_to_value={"A": 60.0, "B": 30.0, "C": 15.0, "D": 5.0},
            default=20.0,
        )
        assert out.tolist() == [60.0, 30.0, 15.0, 5.0, 20.0]


@pytest.mark.unit
class TestRunoffCoefficient:
    def test_increases_with_saturation(self) -> None:
        out = kernels.runoff_coefficient(
            hsg=np.array(["B", "B"]),
            slope_deg=np.array([0.0, 0.0]),
            saturation=np.array([0.0, 1.0]),
            hsg_to_base={"B": 0.2}, base_default=0.3,
            slope_factor=0.005, saturation_factor=0.5,
        )
        assert out[1] > out[0]

    def test_clipped_at_one(self) -> None:
        out = kernels.runoff_coefficient(
            hsg=np.array(["D"]),
            slope_deg=np.array([100.0]),
            saturation=np.array([1.0]),
            hsg_to_base={"D": 0.6}, base_default=0.3,
            slope_factor=0.005, saturation_factor=0.5,
        )
        assert out[0] == 1.0


@pytest.mark.unit
class TestSurfaceRunoff:
    def test_basic(self) -> None:
        out = kernels.surface_runoff(np.array([10.0]), np.array([0.4]))
        assert out[0] == pytest.approx(4.0)


@pytest.mark.unit
class TestEffectivePrecip:
    def test_no_runoff(self) -> None:
        out = kernels.effective_precipitation(np.array([5.0]), np.array([0.0]))
        assert out[0] == 5.0

    def test_full_runoff_floored(self) -> None:
        out = kernels.effective_precipitation(np.array([5.0]), np.array([10.0]))
        assert out[0] == 0.0


@pytest.mark.unit
class TestActualInfiltration:
    def test_takes_min(self) -> None:
        out = kernels.actual_infiltration(
            p_eff_mm=np.array([10.0, 50.0, 50.0]),
            i_cap_mm=np.array([20.0, 20.0, 20.0]),
            capacity_remaining_mm=np.array([100.0, 100.0, 5.0]),
        )
        # row 0 limited by p_eff (10); row 1 by i_cap (20); row 2 by capacity (5)
        assert out.tolist() == [10.0, 20.0, 5.0]


@pytest.mark.unit
class TestDrainage:
    def test_below_field_zero(self) -> None:
        out = kernels.drainage_above_field_capacity(
            np.array([100.0]), field_capacity_mm=np.array([130.0]), k_drain=0.1,
        )
        assert out[0] == 0.0

    def test_above_field(self) -> None:
        out = kernels.drainage_above_field_capacity(
            np.array([200.0]), field_capacity_mm=np.array([130.0]), k_drain=0.1,
        )
        assert out[0] == pytest.approx(7.0)


@pytest.mark.unit
class TestETa:
    def test_water_stress(self) -> None:
        out = kernels.actual_evapotranspiration(
            np.array([5.0, 5.0]), np.array([1.0, 0.0]),
        )
        assert out.tolist() == [5.0, 0.0]


@pytest.mark.unit
class TestSoilSaturation:
    def test_basic(self) -> None:
        out = kernels.soil_saturation(np.array([100.0, 50.0]), np.array([200.0, 100.0]))
        assert out.tolist() == [0.5, 0.5]

    def test_zero_capacity_is_zero(self) -> None:
        out = kernels.soil_saturation(np.array([100.0]), np.array([0.0]))
        assert out[0] == 0.0


@pytest.mark.unit
class TestUpdateSoilStorage:
    def test_basic_update(self) -> None:
        out = kernels.update_soil_storage(
            np.array([100.0]),
            infiltration_mm=np.array([10.0]),
            eta_mm=np.array([3.0]),
            drain_mm=np.array([2.0]),
            lateral_net_mm=np.array([0.0]),
            capacity_mm=np.array([200.0]),
        )
        assert out[0] == pytest.approx(105.0)

    def test_clipped_at_capacity(self) -> None:
        out = kernels.update_soil_storage(
            np.array([180.0]),
            infiltration_mm=np.array([100.0]),
            eta_mm=np.array([0.0]),
            drain_mm=np.array([0.0]),
            lateral_net_mm=np.array([0.0]),
            capacity_mm=np.array([200.0]),
        )
        assert out[0] == 200.0

    def test_clipped_at_zero(self) -> None:
        out = kernels.update_soil_storage(
            np.array([10.0]),
            infiltration_mm=np.array([0.0]),
            eta_mm=np.array([100.0]),
            drain_mm=np.array([0.0]),
            lateral_net_mm=np.array([0.0]),
            capacity_mm=np.array([200.0]),
        )
        assert out[0] == 0.0


@pytest.mark.unit
class TestLateralNetFlow:
    def test_zero_eta_zero(self) -> None:
        out = kernels.lateral_net_flow(
            np.array([100.0]), np.array([200.0]), eta=0.0,
        )
        assert out[0] == 0.0

    def test_inflow_when_neighbors_wetter(self) -> None:
        out = kernels.lateral_net_flow(
            np.array([100.0]), np.array([200.0]), eta=0.1,
        )
        assert out[0] == pytest.approx(10.0)

    def test_bound(self) -> None:
        out = kernels.lateral_net_flow(
            np.array([0.0]), np.array([1000.0]), eta=1.0, bound_mm=50.0,
        )
        assert out[0] == 50.0


@pytest.mark.unit
class TestFlowConcentration:
    def test_product(self) -> None:
        out = kernels.flow_concentration(np.array([5.0]), np.array([10.0]))
        assert out[0] == 50.0


@pytest.mark.unit
class TestPondingProxy:
    def test_higher_at_low_slope_high_twi(self) -> None:
        a = kernels.ponding_proxy(
            flow_concentration_mm=np.array([10.0]),
            slope_deg=np.array([0.5]),
            twi=np.array([15.0]),
        )
        b = kernels.ponding_proxy(
            flow_concentration_mm=np.array([10.0]),
            slope_deg=np.array([20.0]),
            twi=np.array([5.0]),
        )
        assert a[0] > b[0]


@pytest.mark.unit
class TestShallowGroundwaterProxy:
    def test_unit_interval(self) -> None:
        out = kernels.shallow_groundwater_proxy(
            np.array([0.5]),
            saturation=np.array([0.5]),
            drainage_mm=np.array([1.0]),
            twi=np.array([5.0]),
            alpha=0.1,
        )
        assert 0.0 <= out[0] <= 1.0

    def test_invalid_alpha_raises(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            kernels.shallow_groundwater_proxy(
                np.array([0.5]),
                saturation=np.array([0.5]),
                drainage_mm=np.array([1.0]),
                twi=np.array([5.0]),
                alpha=0.0,
            )


@pytest.mark.unit
class TestRollingDelegations:
    def test_wetness_persistence(self) -> None:
        out = kernels.wetness_persistence(np.array([0.0, 1.0, 0.5]), window=3)
        assert out[2] == pytest.approx(0.5)

    def test_antecedent_precipitation(self) -> None:
        out = kernels.antecedent_precipitation(np.array([1.0, 2.0, 3.0]), window=3)
        assert out[2] == pytest.approx(6.0)


@pytest.mark.unit
class TestClimaticWaterDeficit:
    def test_positive(self) -> None:
        out = kernels.climatic_water_deficit(np.array([5.0]), np.array([1.0]))
        assert out[0] == pytest.approx(4.0)

    def test_zero_floor(self) -> None:
        out = kernels.climatic_water_deficit(np.array([1.0]), np.array([5.0]))
        assert out[0] == 0.0
