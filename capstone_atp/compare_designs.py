"""Cf = 1.5 pF vs Cf = 1.4 pF, simple vs SPICE-calibrated bandwidth model -> docs/design_comparison.md."""
import sys
from pathlib import Path
from .validator import SystemSpecs, run_atp_validation

# LTspice AC measurements (data/inputs/Project_12_LTspice_AC_BW_check.txt), MHz
SPICE_F3DB = {1.5: 12.567, 1.4: 13.905}


def _run(cf, model, trials, seed, data_dir):
    r = run_atp_validation(SystemSpecs(cf_pf=cf, bw_model=model), n_trials=trials, seed=seed, search_dir=data_dir)
    bw_fail = [c for g, c in r.failure_breakdown.items() if g.startswith("Bandwidth")][0]
    return r.nominal["bw_mhz"], bw_fail, r.yield_pct


def main(out_dir="docs", data_dir="data/inputs", trials=5000, seed=42):
    lines = [
        f"# Design comparison (N = {trials} Monte Carlo builds, seed {seed})", "",
        "BW spec: >= 10 MHz. Yield target: >= 95 %.", "",
        "| Cf [pF] | LTspice -3 dB [MHz] | Simple model BW [MHz] | Simple model yield | SPICE-calibrated BW [MHz] | SPICE-calibrated yield |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cf in (1.5, 1.4):
        bs, fs, ys = _run(cf, "simple", trials, seed, data_dir)
        bc, fc, yc = _run(cf, "spice", trials, seed, data_dir)
        lines.append(f"| {cf:.1f} | {SPICE_F3DB[cf]:.2f} | {bs:.2f} | {ys:.1f} % ({fs} BW fails) | {bc:.2f} | {yc:.1f} % ({fc} BW fails) |")
    lines += ["", "The simple model (1/(2*pi*Rf*Cf)) is conservative by about 20 % against LTspice. "
              "The calibrated model is an empirical fit to the two LTspice points (error about 1 %)."]
    text = "\n".join(lines) + "\n"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "design_comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:2])
