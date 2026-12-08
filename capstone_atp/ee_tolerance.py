"""
ee_tolerance.py - lens-tolerance contribution to detector capture, from the Project 10 Zemax Monte Carlo.

Replays each of the 100 Monte Carlo builds of Project 10 (radii, thicknesses, indices, element and
surface decenter/tilt, compensator back focus) through an independent sequential ray tracer, and
computes for the 632.8 nm laser (on axis):
  * polychromatic RMS spot radius (F/d/C, 6-ring hexapolar)  -> validation against the Zemax column
  * lateral spot-centroid shift and the equivalent beam pointing error
  * EE inside the 400 um detector radius, with the detector fixed on the optical axis,
    (a) with the compensator applied (detector refocused) and (b) with the detector left at nominal.

Run:  python -m capstone_atp.ee_tolerance data/inputs/Project_10_Monte_Carlo_Tolerancing_Results.txt
"""
import sys
import numpy as np
from . import ee_raytrace as rt

NOMINAL_COMP_MM = 2.32678150243789
S_ND = {"N-BK7": 1.51680003450059, "N-SF11": 1.78471994231005}


def load_mc(path):
    rows = [l.split("\t") for l in open(path, encoding="utf-8", errors="ignore").read().splitlines() if l.startswith("MC_")]
    out = []
    for r in rows:
        v = [float(x) for x in r[1:] if x.strip() != ""]
        d = {"rms_um": v[0] * 1000.0, "comp": v[1]}
        d["trad"] = v[2:7]
        d["tthi"] = v[7:11]
        d["group"] = [v[11:15], v[15:19]]            # (TEDX, TEDY, TETX, TETY) for surfaces 1-3 and 4-5
        d["surf"] = [v[19 + 4 * k: 23 + 4 * k] for k in range(5)]   # (TSDX, TSDY, TSTX, TSTY)
        d["tind"] = v[44:47]            # v[39:44] are the 5 irregularity (TIRR) values, unused
        out.append(d)
    return out


def rot(tx_deg, ty_deg):
    a, b = np.radians(tx_deg), np.radians(ty_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return rx @ ry


# Same tracer as ee_raytrace.trace, but every surface has its own decenter/tilt frame and the trial's
# radii, thicknesses and indices. test_validator.py checks it reduces to trace() for a nominal trial.
def trace_pert(P, D, lam, trial, comp, z_img_shift=0.0):
    """Trace through the 5 surfaces with the trial's perturbations; returns image-plane points and alive mask."""
    glasses = ["N-BK7", "N-SF11", None, "N-BK7", None]
    sd = [14.0, 14.0, 14.0, 12.0, 12.0]
    curv = [1.0 / r for r in trial["trad"]]
    thick = list(trial["tthi"]) + [comp]
    dn = {0: trial["tind"][0] - S_ND["N-BK7"], 1: trial["tind"][1] - S_ND["N-SF11"], 3: trial["tind"][2] - S_ND["N-BK7"]}
    zs = np.concatenate([[0.0], np.cumsum(thick)])
    groups = {0: (0, trial["group"][0]), 1: (0, trial["group"][0]), 2: (0, trial["group"][0]),
              3: (3, trial["group"][1]), 4: (3, trial["group"][1])}
    P = P.copy()
    D = D.copy()
    alive = np.ones(len(P), bool)
    n1 = 1.0
    for k in range(5):
        first, (gdx, gdy, gtx, gty) = groups[k]
        Rg = rot(gtx, gty)
        G = np.array([gdx, gdy, zs[first]])
        sdx, sdy, stx, sty = trial["surf"][k]
        Rk = Rg @ rot(stx, sty)
        Ok = G + Rg @ np.array([sdx, sdy, zs[k] - zs[first]])   # surface vertex in the group frame, plus surface decenter
        Pl = (P - Ok) @ Rk
        Dl = D @ Rk
        c = curv[k]
        B = Dl[:, 2] - c * (Pl * Dl).sum(1)
        C = c * (Pl ** 2).sum(1) - 2 * Pl[:, 2]
        disc = B ** 2 - c * C
        alive &= disc >= 0
        th = C / (B + np.sqrt(np.clip(disc, 0, None)))
        Pl = Pl + th[:, None] * Dl
        alive &= (Pl[:, 0] ** 2 + Pl[:, 1] ** 2) <= sd[k] ** 2
        Nl = np.stack([c * Pl[:, 0], c * Pl[:, 1], c * Pl[:, 2] - 1.0], 1)
        Nl /= np.linalg.norm(Nl, axis=1)[:, None]
        N = Nl @ Rk.T
        P = Pl @ Rk.T + Ok
        N[(N * D).sum(1) > 0] *= -1
        g = glasses[k]
        n2 = rt.index(g, lam) + (dn.get(k, 0.0) if g else 0.0)
        mu = n1 / n2
        cosI = -(N * D).sum(1)
        sin2T = mu ** 2 * (1 - cosI ** 2)
        alive &= sin2T <= 1
        cosT = np.sqrt(np.clip(1 - sin2T, 0, None))
        D = mu * D + (mu * cosI - cosT)[:, None] * N
        D /= np.linalg.norm(D, axis=1)[:, None]
        n1 = n2
    z_img = zs[5] + z_img_shift
    P = P + ((z_img - P[:, 2]) / D[:, 2])[:, None] * D
    return P, alive


def spot_pert(trial, comp, waves, rings=6, uniform_n=None, z_img_shift=0.0):
    px, py = rt.hexapolar(rings) if uniform_n is None else rt.disk_uniform(uniform_n)
    pts = []
    for lam in waves:
        P0 = np.stack([px * rt.EPD / 2, py * rt.EPD / 2, np.full(len(px), rt.ZEP)], 1)
        D0 = np.tile([0.0, 0.0, 1.0], (len(px), 1))
        P, al = trace_pert(P0, D0, lam, trial, comp, z_img_shift)
        pts.append(P[:, :2][al])
    return np.vstack(pts) * 1000.0


def nominal_trial():
    return {"trad": [1 / s[0] for s in rt.SURF], "tthi": [s[1] for s in rt.SURF[:4]],
            "group": [[0, 0, 0, 0], [0, 0, 0, 0]], "surf": [[0, 0, 0, 0]] * 5,
            "tind": [S_ND["N-BK7"], S_ND["N-SF11"], S_ND["N-BK7"]]}


if __name__ == "__main__":
    path = sys.argv[1]
    mc = load_mc(path)
    nom = nominal_trial()
    # The P10 nominal back focus (2.3268 mm) is offset from the Project 11 lens file (2.5 mm); only the
    # compensator SHIFT relative to nominal is physical here, so it is applied on top of 2.5 mm.
    r0 = rt.rms_about_centroid(spot_pert(nom, 2.5, rt.WAVES_FDC))
    print(f"nominal polychromatic RMS at 2.5 mm: {r0:.3f} um (Project 11 Zemax spot report 230.821 um)")

    # sensitivity: lateral centroid shift per degree of beam angle (nominal lens, compensated focus)
    cy = rt.spot(0.1, [rt.LASER_UM], uniform_n=3000, back_shift=0.0).mean(0)
    um_per_deg = abs(cy[1]) / 0.1
    print(f"centroid sensitivity at the image plane: {um_per_deg:.1f} um per deg of pointing")

    rows = []
    for t in mc:
        comp = 2.5 + (t["comp"] - NOMINAL_COMP_MM)
        s_poly = spot_pert(t, comp, rt.WAVES_FDC)
        rms = rt.rms_about_centroid(s_poly)
        s_c = spot_pert(t, comp, [rt.LASER_UM], uniform_n=3000)
        cen = s_c.mean(0)
        ee_c = rt.ee_fraction(s_c, center=[0.0, 0.0])
        s_u = spot_pert(t, 2.5, [rt.LASER_UM], uniform_n=3000)
        ee_u = rt.ee_fraction(s_u, center=[0.0, 0.0])
        rows.append((t["rms_um"], rms, cen[0], cen[1], ee_c, ee_u, t["comp"] - NOMINAL_COMP_MM))
    a = np.array(rows)
    print(f"RMS replay vs Zemax column: mean diff {np.mean(a[:,1]-a[:,0]):+.1f} um, max |diff| {np.abs(a[:,0]-a[:,1]).max():.1f} um "
          f"(P10 nominal geometry differs slightly from the P11 file, so this is a consistency check, not a match)")
    shift = np.hypot(a[:, 2], a[:, 3])
    print(f"lateral centroid shift (compensated): mean {shift.mean():.1f} um, max {shift.max():.1f} um")
    sig_xy = np.sqrt(0.5 * (a[:, 2] ** 2 + a[:, 3] ** 2).mean())
    print(f"equivalent pointing sigma per axis: {sig_xy / um_per_deg:.3f} deg")
    print(f"EE400 with compensator: min {a[:,4].min()*100:.2f}%  mean {a[:,4].mean()*100:.2f}%  below98: {(a[:,4]<0.98).sum()}/100")
    print(f"EE400 detector fixed   : min {a[:,5].min()*100:.2f}%  mean {a[:,5].mean()*100:.2f}%  below98: {(a[:,5]<0.98).sum()}/100")
    np.savetxt("ee_tolerance_trials.csv", a, delimiter=",", header="zemax_rms_um,raytrace_rms_um,cx_um,cy_um,ee_comp,ee_fixed,comp_shift_mm", comments="")
