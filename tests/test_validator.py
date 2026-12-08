import os
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capstone_atp.validator import (
    EETable, SystemSpecs, compute_tia_bandwidth_mhz, load_upstream_telemetry, run_atp_validation,
)

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data" / "inputs"


@pytest.fixture(scope="module")
def ee_table():
    return EETable(SystemSpecs().ee_grid_path)


def test_bandwidth_formula_matches_hand_calculation():
    # 1 / (2*pi*10k*1.5pF) = 10.61 MHz
    assert compute_tia_bandwidth_mhz(10_000.0, 1.5) == pytest.approx(10.61, abs=0.01)


def test_ee_on_axis_full_capture_and_drops_with_pointing(ee_table):
    assert ee_table(0.0, 0.0) > 0.999
    assert ee_table(0.0, 0.8) < ee_table(0.0, 0.0)


def test_ingest_extracts_plateau_not_overshoot_peak():
    specs = SystemSpecs()
    src = load_upstream_telemetry(specs, str(INPUTS))
    assert "LTspice" in src
    assert specs.i_laser_ma == pytest.approx(219.96, abs=0.05)      # 221.72 mA would be the turn-off overshoot
    assert specs.v_bias_offset_v == pytest.approx(0.020, abs=0.001)


def test_nominal_output_inside_atp_window():
    res = run_atp_validation(SystemSpecs(), n_trials=500, seed=1, auto_ingest=False)
    assert 2.50 <= res.nominal["v_total"] <= 3.30
    assert res.nominal["ee_pct"] > 99.0


def test_yield_is_a_percentage_and_reproducible():
    a = run_atp_validation(SystemSpecs(), n_trials=500, seed=7, auto_ingest=False)
    b = run_atp_validation(SystemSpecs(), n_trials=500, seed=7, auto_ingest=False)
    assert 0.0 <= a.yield_pct <= 100.0
    assert a.yield_pct == b.yield_pct


def test_calibrated_bandwidth_reproduces_ltspice_within_two_percent():
    spice = {1.4: 13.905, 1.5: 12.567}   # MHz, data/inputs/Project_12_LTspice_AC_BW_check.txt
    off = SystemSpecs().cf_parasitic_pf
    for cf, f3db in spice.items():
        assert compute_tia_bandwidth_mhz(10_000.0, cf, off) == pytest.approx(f3db, rel=0.02)


def test_smaller_feedback_capacitor_gives_more_bandwidth():
    assert compute_tia_bandwidth_mhz(10_000.0, 1.4) > compute_tia_bandwidth_mhz(10_000.0, 1.5)


def test_simple_bandwidth_model_is_more_pessimistic_than_calibrated():
    simple = run_atp_validation(SystemSpecs(bw_model="simple"), n_trials=3000, seed=3, auto_ingest=False)
    calib = run_atp_validation(SystemSpecs(bw_model="spice"), n_trials=3000, seed=3, auto_ingest=False)
    assert calib.yield_pct >= simple.yield_pct


def test_perturbed_tracer_reduces_to_reference_tracer_for_nominal_trial():
    from capstone_atp import ee_raytrace as rt
    from capstone_atp.ee_tolerance import nominal_trial, spot_pert
    ref = rt.rms_about_centroid(rt.spot(0.0, rt.WAVES_FDC))
    pert = rt.rms_about_centroid(spot_pert(nominal_trial(), 2.5, rt.WAVES_FDC))
    assert pert == pytest.approx(ref, rel=1e-6)
