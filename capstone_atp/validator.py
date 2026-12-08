"""
Project 12: end-to-end link model and ATP validation.

Chain: environment (BME280 T and P) -> optics (ray-traced encircled energy) -> laser, PIN photodiode,
LT1818 TIA -> ADC. A Monte Carlo of virtual builds is checked against the ATP gates (ADC window,
EE, TIA bandwidth), and a thermal sweep and pointing budget are reported.

Where the numbers come from:
  - EE: lookup table made by ee_raytrace.py from the Project 11 Zemax lens, vs focus and pointing error.
  - Laser current and DC offset: read from the Project 11 LTspice export (plateau, not the turn-off overshoot).
  - Focus sigma: Project 10 Zemax Monte Carlo back-focus spread. Lens pointing sigma: ee_tolerance.py replay.
  - Mount alignment: not in any file, so it is an explicit assumption (mount_sigma_deg).
  - TIA bandwidth: fitted to LTspice AC runs, see SystemSpecs.

Run:  python -m capstone_atp.validator --data-dir data/inputs --out docs
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"


@dataclass
class SystemSpecs:
    """Nominal hardware parameters, tolerances and ATP limits."""
    # --- environment (BME280) ---
    t_lab_c: float = 24.43
    p_lab_hpa: float = 1009.92
    t_sigma_c: float = 0.50
    p_sigma_hpa: float = 1.50

    # --- optics ---
    lambda_um: float = 0.6328
    r_detector_um: float = 400.0          # embedded in the EE table
    opt_trans: float = 0.92
    ee_grid_path: str = str(DATA_DIR / "ee_grid_632nm.csv")

    # --- laser ---
    i_laser_ma: float = 219.96            # plateau (not the 221.72 mA overshoot peak)
    i_laser_rel_sigma: float = 0.015
    slope_eff_wa: float = 0.35
    coupling_factor: float = 0.01

    # --- electronics ---
    resp_aw: float = 0.42
    rf_ohm: float = 10000.0
    rf_rel_sigma: float = 0.01
    cf_pf: float = 1.50
    cf_rel_sigma: float = 0.04
    # TIA bandwidth model. "simple" = 1/(2*pi*Rf*Cf) (feedback pole only, conservative here).
    # "spice" = 1/(2*pi*Rf*(Cf - cf_parasitic_pf)), with the offset fitted to the LTspice AC runs
    # (data/inputs/Project_12_LTspice_AC_BW_check.txt: 13.91 MHz @ 1.4 pF, 12.57 MHz @ 1.5 pF; fit error ~1%).
    # Valid near Cf = 1.4..1.5 pF; the 1/Rf scaling is assumed, not simulated.
    bw_model: str = "spice"
    cf_parasitic_pf: float = 0.245
    # Defocus vs temperature and air index. Carried over unchanged from the original Project 12 script; not derived
    # from the Zemax data. Over the 15-60 degC sweep the resulting defocus keeps EE at 100 %.
    defocus_um_per_degc: float = 1.85
    defocus_air_coeff: float = 1200.0
    v_bias_offset_v: float = 0.020        # DC offset with no light (LTspice), likely op-amp bias

    # --- assembly tolerances ---
    focus_sigma_mm: float = 0.089         # Project 10 Monte Carlo, std of back-focus shift (N=100)
    pointing_sigma_deg: float = 0.045     # lens-only, per axis (ee_tolerance.py replay of Project 10 MC, N=100)
    mount_sigma_deg: float = 0.0          # laser/detector mount alignment: ASSUMPTION (see budget in report)
    focus_source: str = "Project 10 Monte Carlo (N=100)"
    pointing_source: str = "Zemax tolerance replay, lens-only (N=100)"

    # --- ATP limits ---
    atp_v_min_v: float = 2.50
    atp_adc_max_v: float = 3.30
    atp_ee_min_pct: float = 98.0
    atp_bw_min_mhz: float = 10.00
    atp_yield_min_pct: float = 95.0


@dataclass
class ATPValidationResult:
    specs: SystemSpecs
    telemetry_source: str
    nominal: Dict[str, float]
    sweep: Dict[str, np.ndarray]
    mc: Dict[str, np.ndarray]
    yield_pct: float
    pass_count: int
    total_trials: int
    failure_breakdown: Dict[str, int] = field(default_factory=dict)
    sensitivity: Dict[float, float] = field(default_factory=dict)
    max_total_pointing_deg: Optional[float] = None    # largest total pointing sigma that still meets the yield target


# Upstream data ingest
def load_upstream_telemetry(specs: SystemSpecs, search_dir: str = ".") -> str:
    """Ingests BME280 CSV and the Project 11 LTspice export if present in search_dir."""
    base = Path(search_dir)
    used = []

    bme = sorted(base.glob("*bme280*.csv"))
    if bme:
        try:
            df = pd.read_csv(bme[0])
            tc = next((c for c in df.columns if "temp" in c.lower()), None)
            pc = next((c for c in df.columns if "pres" in c.lower()), None)
            if tc:
                specs.t_lab_c = float(df[tc].mean())
            if pc:
                specs.p_lab_hpa = float(df[pc].mean())
            used.append(f"BME280({bme[0].name})")
        except (OSError, ValueError, KeyError) as err:
            warnings.warn(f"BME280 file {bme[0].name} could not be used: {err}")

    spice = [f for f in sorted(base.glob("*Project_11*.txt")) if "Summary" not in f.name and "Report" not in f.name]
    if spice:
        try:
            raw = spice[0].read_bytes()
            enc = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw[:100] else "utf-8"
            df = pd.read_csv(spice[0], sep=r"\s+", encoding=enc)
            df.columns = [c.strip() for c in df.columns]
            i_ma = df["I(D1)"].to_numpy() * 1e3
            # plateau = median of the "on" samples; max() would return the overshoot peak
            specs.i_laser_ma = float(np.median(i_ma[i_ma > 0.9 * i_ma.max()]))
            if "V(v_rx)" in df.columns and "time" in df.columns:
                base_mask = df["time"].to_numpy() < 90e-9
                specs.v_bias_offset_v = float(abs(np.median(df["V(v_rx)"].to_numpy()[base_mask])))
            used.append(f"LTspice({spice[0].name})")
        except (OSError, ValueError, KeyError) as err:
            warnings.warn(f"LTspice export {spice[0].name} could not be used: {err}")

    return " + ".join(used) if used else "Nominal Calibrated Baseline"


# Optics: ray-traced EE table and air index
class EETable:
    """Bilinear lookup of encircled energy [0-1] vs focus error [mm] and pointing error [deg]."""

    def __init__(self, path: str):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"{p.name} not found - run: python -m capstone_atp.ee_raytrace capstone_atp/data")
        header = p.read_text().splitlines()[0].split(",")
        self.pt = np.array([float(x) for x in header[1:]])
        raw = np.loadtxt(p, delimiter=",", skiprows=1)
        self.dz = raw[:, 0]
        self.ee = raw[:, 1:]

    def __call__(self, dz_mm, pointing_deg):
        dz = np.clip(dz_mm, self.dz[0], self.dz[-1])
        pt = np.clip(np.abs(pointing_deg), self.pt[0], self.pt[-1])
        i = np.clip(np.searchsorted(self.dz, dz) - 1, 0, len(self.dz) - 2)
        j = np.clip(np.searchsorted(self.pt, pt) - 1, 0, len(self.pt) - 2)
        tx = (dz - self.dz[i]) / (self.dz[i + 1] - self.dz[i])
        ty = (pt - self.pt[j]) / (self.pt[j + 1] - self.pt[j])
        v = (self.ee[i, j] * (1 - tx) * (1 - ty) + self.ee[i + 1, j] * tx * (1 - ty)
             + self.ee[i, j + 1] * (1 - tx) * ty + self.ee[i + 1, j + 1] * tx * ty)
        return v / 100.0


def air_refractive_index(t_c, p_hpa, lambda_um: float = 0.6328):
    """Air refractive index (Edlen dispersion, scaled to T and P)."""
    inv2 = (1.0 / lambda_um) ** 2
    n_std = 1.0 + 1e-8 * (8342.54 + 2406147.0 / (130.0 - inv2) + 15998.0 / (38.9 - inv2))
    return 1.0 + (n_std - 1.0) * (p_hpa / 1013.25) * (288.15 / (t_c + 273.15))


def compute_tia_bandwidth_mhz(rf_ohm, cf_pf, cf_offset_pf=0.0):
    """-3 dB bandwidth [MHz] = 1/(2*pi*Rf*(Cf - offset)).
    offset = 0 gives the plain feedback-pole formula (ignores op-amp GBW and input capacitance)."""
    return 1.0 / (2.0 * np.pi * rf_ohm * (cf_pf - cf_offset_pf) * 1e-12) / 1e6


# Link model (accepts scalars or arrays)
def simulate_link(t_c, p_hpa, specs: SystemSpecs, ee_table: EETable,
                  pointing_deg=0.0, focus_err_mm=0.0, rf_ohm=None, cf_pf=None, i_ld_ma=None):
    rf = specs.rf_ohm if rf_ohm is None else rf_ohm
    cf = specs.cf_pf if cf_pf is None else cf_pf
    i_ld = specs.i_laser_ma if i_ld_ma is None else i_ld_ma

    n_air = air_refractive_index(t_c, p_hpa, specs.lambda_um)
    n_ref = air_refractive_index(20.0, 1013.25, specs.lambda_um)
    # thermal + air-index defocus plus assembly focus error
    defocus_mm = (specs.defocus_um_per_degc * (t_c - 20.0)
                  - specs.defocus_air_coeff * (n_air - n_ref)) / 1000.0 + focus_err_mm
    ee = ee_table(defocus_mm, pointing_deg)

    p_inc_mw = i_ld * specs.slope_eff_wa * specs.opt_trans * specs.coupling_factor * ee
    i_ph_ua = p_inc_mw * specs.resp_aw * 1e3
    i_dark_na = 2.0 * np.exp((t_c - 25.0) * 0.08)
    v_sig = i_ph_ua * 1e-6 * rf
    v_dark = i_dark_na * 1e-9 * rf
    return {
        "v_sig": v_sig, "v_dark": v_dark,
        "v_total": v_sig + v_dark + specs.v_bias_offset_v,
        "ee_pct": ee * 100.0,
        "bw_mhz": compute_tia_bandwidth_mhz(rf, cf, specs.cf_parasitic_pf if specs.bw_model == "spice" else 0.0),
    }


def _monte_carlo(cfg: SystemSpecs, ee_table: EETable, n: int, seed: int,
                 pointing_sigma: Optional[float] = None) -> Dict[str, np.ndarray]:
    ps = float(np.hypot(cfg.pointing_sigma_deg, cfg.mount_sigma_deg)) if pointing_sigma is None else pointing_sigma
    rng = np.random.default_rng(seed)
    t = rng.normal(cfg.t_lab_c, cfg.t_sigma_c, n)
    p = rng.normal(cfg.p_lab_hpa, cfg.p_sigma_hpa, n)
    rf = rng.normal(cfg.rf_ohm, cfg.rf_ohm * cfg.rf_rel_sigma, n)
    cf = rng.normal(cfg.cf_pf, cfg.cf_pf * cfg.cf_rel_sigma, n)
    ild = rng.normal(cfg.i_laser_ma, cfg.i_laser_ma * cfg.i_laser_rel_sigma, n)
    point = np.hypot(rng.normal(0, ps, n), rng.normal(0, ps, n))   # 2-axis pointing magnitude
    focus = rng.normal(0.0, cfg.focus_sigma_mm, n)
    r = simulate_link(t, p, cfg, ee_table, point, focus, rf, cf, ild)

    v, ee, bw = r["v_total"], r["ee_pct"], r["bw_mhz"]
    gates = {
        "v_min": v >= cfg.atp_v_min_v,
        "v_max": v <= cfg.atp_adc_max_v,
        "ee": ee >= cfg.atp_ee_min_pct,
        "bw": bw >= cfg.atp_bw_min_mhz,
    }
    ok = gates["v_min"] & gates["v_max"] & gates["ee"] & gates["bw"]
    return {"v_total": v, "ee_pct": ee, "bw_mhz": bw, "pointing_deg": point, "focus_mm": focus,
            "pass_mask": ok, **{f"g_{k}": g for k, g in gates.items()}}


def run_atp_validation(specs: Optional[SystemSpecs] = None, n_trials: int = 5000, seed: int = 42,
                       auto_ingest: bool = True, search_dir: str = ".") -> ATPValidationResult:
    cfg = specs if specs is not None else SystemSpecs()
    source = load_upstream_telemetry(cfg, search_dir) if auto_ingest else "Injected Test Specs"
    ee_table = EETable(cfg.ee_grid_path)

    nominal = {k: float(v) for k, v in simulate_link(cfg.t_lab_c, cfg.p_lab_hpa, cfg, ee_table).items()}

    temps = np.linspace(15.0, 60.0, 46)
    s = simulate_link(temps, cfg.p_lab_hpa, cfg, ee_table)
    sweep = {"temps": temps, "v_total": s["v_total"], "v_dark_mv": s["v_dark"] * 1e3, "ee_pct": s["ee_pct"]}

    mc = _monte_carlo(cfg, ee_table, n_trials, seed)
    ok = mc["pass_mask"]
    failures = {
        f"Low Signal (< {cfg.atp_v_min_v:.2f} V)": int((~mc["g_v_min"]).sum()),
        f"ADC Saturation (> {cfg.atp_adc_max_v:.2f} V)": int((~mc["g_v_max"]).sum()),
        f"Low Optical Capture (< {cfg.atp_ee_min_pct:.1f}%)": int((~mc["g_ee"]).sum()),
        f"Bandwidth Violation (< {cfg.atp_bw_min_mhz:.1f} MHz)": int((~mc["g_bw"]).sum()),
    }
    sens = {sg: float(_monte_carlo(cfg, ee_table, 5000, 7, sg)["pass_mask"].mean() * 100.0)
            for sg in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)}

    # pointing budget: largest total (lens + mount) sigma per axis that still reaches the yield target
    if _monte_carlo(cfg, ee_table, 4000, 11, 0.0)["pass_mask"].mean() * 100.0 < cfg.atp_yield_min_pct:
        budget = None                       # even perfect pointing fails (another gate limits the yield)
    else:
        lo, hi = 0.0, 0.6
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if _monte_carlo(cfg, ee_table, 4000, 11, mid)["pass_mask"].mean() * 100.0 >= cfg.atp_yield_min_pct:
                lo = mid
            else:
                hi = mid
        budget = lo

    return ATPValidationResult(cfg, source, nominal, sweep, mc, float(ok.mean() * 100.0), int(ok.sum()),
                               n_trials, failures, sens, budget)


# Report and dashboard
def format_atp_report(res: ATPValidationResult) -> str:
    s, v, bw = res.specs, res.mc["v_total"], res.mc["bw_mhz"]
    status = "PASS" if res.yield_pct >= s.atp_yield_min_pct else "REVIEW REQUIRED"
    lines = [
        "=" * 72,
        "  PROJECT 12: CAPSTONE SYSTEM INTEGRATION & ATP VALIDATION REPORT",
        "=" * 72,
        f"Telemetry Source      : {res.telemetry_source}",
        f"Lab Baseline (BME280) : T = {s.t_lab_c:.2f} degC, P = {s.p_lab_hpa:.2f} hPa",
        f"Laser Plateau Current : {s.i_laser_ma:.2f} mA",
        f"Nominal Link Output   : {res.nominal['v_total']:.3f} V (signal {res.nominal['v_sig']:.3f} V + "
        f"bias offset {s.v_bias_offset_v*1e3:.1f} mV + dark {res.nominal['v_dark']*1e3:.2f} mV)",
        f"Detector Capture (EE) : {res.nominal['ee_pct']:.2f}% within {s.r_detector_um:.0f} um PIN radius (ray-traced)",
        f"Nominal TIA Bandwidth : {res.nominal['bw_mhz']:.2f} MHz (Spec: >= {s.atp_bw_min_mhz:.2f} MHz)",
        f"Thermal Sweep (15-60C): {res.sweep['v_total'].min():.3f} V to {res.sweep['v_total'].max():.3f} V "
        f"(Max Dark: {res.sweep['v_dark_mv'].max():.2f} mV, min EE {res.sweep['ee_pct'].min():.2f}%)",
        "-" * 72,
        f"System Monte Carlo    : N = {res.total_trials} | Mean = {v.mean():.3f} V | 1-Sigma = {v.std()*1e3:.1f} mV",
        f"Min / Max MC Output   : {v.min():.3f} V / {v.max():.3f} V (ADC Ceiling: {s.atp_adc_max_v:.2f} V)",
        f"MC -3dB Bandwidth     : Mean = {bw.mean():.2f} MHz | Min = {bw.min():.2f} MHz",
        f"End-to-End ATP Yield  : {res.yield_pct:.1f}% ({res.pass_count}/{res.total_trials} builds qualified) [{status}]",
        "-" * 72,
        "ATP Gate Failure Breakdown (a build can fail several gates):",
    ]
    lines += [f"  * {g:<40}: {c} builds failed" for g, c in res.failure_breakdown.items()]
    lines += [
        "-" * 72,
        "Tolerance Inputs:",
        f"  Focus sigma    = {s.focus_sigma_mm:.3f} mm   [{s.focus_source}]",
        f"  Pointing sigma = {s.pointing_sigma_deg:.3f} deg/axis, lens only [{s.pointing_source}]",
        f"  Mount sigma    = {s.mount_sigma_deg:.3f} deg/axis [ASSUMPTION: laser/detector alignment is in no source file]",
        "Pointing budget for the yield target:",
        (f"  Total (lens + mount) pointing sigma must stay <= {res.max_total_pointing_deg:.3f} deg/axis for Yield >= "
         f"{s.atp_yield_min_pct:.0f}%  -> mount allowance <= "
         f"{np.sqrt(max(res.max_total_pointing_deg**2 - s.pointing_sigma_deg**2, 0.0)):.3f} deg/axis")
        if res.max_total_pointing_deg is not None else
        f"  Not reachable: even zero pointing error gives Yield < {s.atp_yield_min_pct:.0f}% (another gate limits it, see breakdown)",
        "Yield sensitivity to total pointing sigma (N = 5000 each):",
    ]
    lines += [f"  sigma_pointing = {k:.2f} deg -> Yield = {y:5.1f}%" for k, y in res.sensitivity.items()]
    lines += [
        "-" * 72,
        "Data provenance:",
        "  MEASURED  : ambient T and P (BME280 on Raspberry Pi 3B+)",
        "  SIMULATED : EE (own ray tracer on the Project 11 Zemax file), laser plateau and DC offset (LTspice),",
        "              back-focus and lens tilt/decenter spread (Project 10 Zemax Monte Carlo replay)",
        "  ASSUMED   : Rf/Cf/laser tolerances, slope efficiency, responsivity, coupling, mount alignment",
        "-" * 72,
        "Notes:",
        "  * LTspice V(v_rx) is NEGATIVE (about -3 V). The ADC (0-3.3 V) needs polarity inversion and",
        "    protection against the -5 V rail; this model reports the magnitude.",
        "  * Bias offset origin (LT1818 input bias) is unverified against the SPICE model.",
        ("  * TIA bandwidth: empirical fit to LTspice AC runs (-3 dB = 13.91 MHz @ 1.4 pF, 12.57 MHz @ 1.5 pF;"
         " no peaking). 1/Rf scaling assumed."
         if s.bw_model == "spice" else
         "  * TIA bandwidth is the feedback pole only (no GBW or input capacitance); LTspice shows ~20% more."),
        "=" * 72,
    ]
    return "\n".join(lines)


def plot_capstone_dashboard(res: ATPValidationResult, output_png: str) -> None:
    s, mc, sw = res.specs, res.mc, res.sweep
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    fig.suptitle("Project 12: End-to-End Electro-Optical Capstone Validation", fontsize=13, fontweight="bold")
    a1, a2, a3, a4 = axes.flat

    a1.plot(sw["temps"], sw["v_total"], color="#1f78b4", lw=2.2, label="Total output |V_rx|")
    a1.axvline(s.t_lab_c, color="green", ls="--", label=f"BME280 lab ({s.t_lab_c:.2f} C)")
    a1.axhline(s.atp_adc_max_v, color="red", ls="-.", label=f"{s.atp_adc_max_v:.1f} V ADC ceiling")
    a1.axhline(s.atp_v_min_v, color="gray", ls=":", label=f"{s.atp_v_min_v:.1f} V min spec")
    a1.set_ylim(2.4, 3.4)
    a1.set_title("Thermal Envelope: TIA Output vs. Temperature")
    a1.set_xlabel("Temperature [degC]")
    a1.set_ylabel("Output Voltage [V]")
    a1.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    a1.grid(True, ls=":")

    a2.plot(sw["temps"], sw["v_dark_mv"], color="#d95f02", lw=2.2, label="PIN dark-current offset")
    a2.axhline(s.v_bias_offset_v * 1e3, color="gray", ls="--", label=f"Op-amp bias offset ({s.v_bias_offset_v*1e3:.0f} mV)")
    a2.set_yscale("log")
    a2.set_title("Offsets: PIN Dark Current vs. Op-amp Bias")
    a2.set_xlabel("Temperature [degC]")
    a2.set_ylabel("Voltage Offset [mV]")
    a2.legend(loc="center left", fontsize=8.5)
    a2.grid(True, ls=":", which="both")

    a3.hist(mc["v_total"], bins=30, color="#33a02c", edgecolor="black", alpha=0.82)
    a3.axvline(mc["v_total"].mean(), color="navy", ls="--", lw=1.6, label=f"Mean: {mc['v_total'].mean():.3f} V")
    a3.axvline(s.atp_adc_max_v, color="red", ls="-.", lw=1.6, label=f"{s.atp_adc_max_v:.1f} V ADC limit")
    a3.set_title(f"System Monte Carlo (N={res.total_trials}) | Yield: {res.yield_pct:.1f}%")
    a3.set_xlabel("End-to-End Output Voltage [V]")
    a3.set_ylabel("Trial Count")
    a3.legend(loc="upper left", fontsize=8.5)
    a3.grid(True, ls=":")

    ok = mc["pass_mask"]
    a4.scatter(mc["pointing_deg"][ok], mc["ee_pct"][ok], s=14, alpha=0.4, color="#6a3d9a", label="ATP PASS")
    if (~ok).any():
        a4.scatter(mc["pointing_deg"][~ok], mc["ee_pct"][~ok], s=24, alpha=0.85, color="#e31a1c", marker="x", label="ATP FAIL")
    a4.axhline(s.atp_ee_min_pct, color="black", ls="--", lw=1.2, label=f"EE spec ({s.atp_ee_min_pct:.0f}%)")
    a4.set_title("Pointing Error vs. Detector Capture")
    a4.set_xlabel("Pointing error magnitude [deg]")
    a4.set_ylabel("Encircled energy in 400 um [%]")
    a4.legend(loc="lower left", fontsize=8.5)
    a4.grid(True, ls=":")

    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Project 12 end-to-end ATP validation")
    ap.add_argument("--data-dir", default="data/inputs", help="folder with the BME280 CSV / LTspice export")
    ap.add_argument("--out", default=".", help="output folder for the report and dashboard")
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cf-pf", type=float, default=None, help="override the TIA feedback capacitor [pF]")
    ap.add_argument("--bw-model", choices=["spice", "simple"], default="spice", help="TIA bandwidth model")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    a = ap.parse_args(argv)
    specs = SystemSpecs(bw_model=a.bw_model) if a.cf_pf is None else SystemSpecs(cf_pf=a.cf_pf, bw_model=a.bw_model)
    res = run_atp_validation(specs, n_trials=a.trials, seed=a.seed, auto_ingest=True, search_dir=a.data_dir)
    text = format_atp_report(res)
    print(text)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"ATP_Report{a.tag}.txt").write_text(text + "\n", encoding="utf-8")
    plot_capstone_dashboard(res, str(out / f"Dashboard{a.tag}.png"))
    print(f"\nSaved: {out / f'ATP_Report{a.tag}.txt'} and {out / f'Dashboard{a.tag}.png'}")


if __name__ == "__main__":
    main()
