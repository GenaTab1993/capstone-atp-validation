"""
Independent sequential ray tracer for the Project 11 Zemax lens (doublet + field flattener).

Purpose: compute geometric encircled energy (EE) inside the PIN-detector radius straight from the lens
prescription, instead of assuming a Gaussian spot.

Validation: with a 6-ring hexapolar pupil sampling and no ray aiming, the RMS spot radius reproduces the
Zemax spot-diagram report (230.821 / 170.842 / 409.948 um at 0 / 7 / 14 deg) to three decimals.

Usage:
    python -m capstone_atp.ee_raytrace [output_dir]   # validation + EE tables + ee_grid_632nm.csv
"""
import sys
from pathlib import Path
import numpy as np

# (curvature [1/mm], thickness after the surface [mm], glass after the surface, semi-diameter [mm])
SURF = [
    (3.762806270323997e-02, 6.0, "N-BK7", 14.0),                 # S1 doublet crown
    (-6.378120762083477e-02, 4.0, "N-SF11", 14.0),               # S2 cemented interface (flint)
    (-3.634543669672471e-02, 26.012665309768195, None, 14.0),    # S3 stop, air gap
    (-8.596956377533993e-02, 1.5, "N-BK7", 12.0),                # S4 field flattener (meniscus)
    (-8.333197163541356e-02, 2.5, None, 12.0),                   # S5 back working distance
]
WAVES_FDC = [0.4861327, 0.5875618, 0.6562725]   # F, d, C lines (equal weights, as in the Zemax WDE)
LASER_UM = 0.6328                               # actual laser wavelength
EPD = 20.0                                      # entrance pupil diameter [mm]
R_DET_UM = 400.0                                # PIN detector radius [um]

# Schott Sellmeier coefficients, wavelength in micrometres
SELL = {
    "N-BK7": ((1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653)),
    "N-SF11": ((1.73759695, 0.313747346, 1.89878101), (0.013188707, 0.0623068142, 155.23629)),
}


def index(glass, lam):
    """Refractive index of a glass (Sellmeier); air = 1."""
    if glass is None:
        return 1.0
    B, C = SELL[glass]
    l2 = lam ** 2
    return np.sqrt(1.0 + sum(b * l2 / (l2 - c) for b, c in zip(B, C)))


def surface_z(back_shift=0.0):
    """Vertex positions and the image-plane position (shifted by back_shift)."""
    z, zs = 0.0, []
    for _, t, _, _ in SURF:
        zs.append(z)
        z += t
    return zs, z + back_shift


def trace(P, D, lam, back_shift=0.0):
    """Trace rays through the 5 spherical surfaces to the image plane. Returns (points, alive mask)."""
    zs, z_img = surface_z(back_shift)
    P = P.copy()
    D = D.copy()
    alive = np.ones(len(P), bool)
    n1 = 1.0
    for (c, t, g, sd), z0 in zip(SURF, zs):
        Q = P - np.array([0, 0, z0])
        B = D[:, 2] - c * (Q * D).sum(1)
        C = c * (Q ** 2).sum(1) - 2 * Q[:, 2]
        disc = B ** 2 - c * C
        alive &= disc >= 0
        t_hit = C / (B + np.sqrt(np.clip(disc, 0, None)))
        P = P + t_hit[:, None] * D
        X = P - np.array([0, 0, z0])
        alive &= (X[:, 0] ** 2 + X[:, 1] ** 2) <= sd ** 2            # clear aperture
        N = np.stack([c * X[:, 0], c * X[:, 1], c * X[:, 2] - 1.0], 1)
        N /= np.linalg.norm(N, axis=1)[:, None]
        N[(N * D).sum(1) > 0] *= -1
        n2 = index(g, lam)
        mu = n1 / n2
        cosI = -(N * D).sum(1)
        sin2T = mu ** 2 * (1 - cosI ** 2)
        alive &= sin2T <= 1
        cosT = np.sqrt(np.clip(1 - sin2T, 0, None))
        D = mu * D + (mu * cosI - cosT)[:, None] * N                  # vector Snell's law
        D /= np.linalg.norm(D, axis=1)[:, None]
        n1 = n2
    P = P + ((z_img - P[:, 2]) / D[:, 2])[:, None] * D                # propagate to the image plane
    return P, alive


def _y_at_stop(P, D, lam):
    zs, _ = surface_z()
    n1 = 1.0
    for k, ((c, t, g, sd), z0) in enumerate(zip(SURF, zs)):
        Q = P - np.array([0, 0, z0])
        B = D[:, 2] - c * (Q * D).sum(1)
        C = c * (Q ** 2).sum(1) - 2 * Q[:, 2]
        P = P + (C / (B + np.sqrt(np.clip(B ** 2 - c * C, 0, None))))[:, None] * D
        if k == 2:
            return P[0, 1]
        X = P - np.array([0, 0, z0])
        N = np.stack([c * X[:, 0], c * X[:, 1], c * X[:, 2] - 1.0], 1)
        N /= np.linalg.norm(N, axis=1)[:, None]
        N[(N * D).sum(1) > 0] *= -1
        n2 = index(g, lam)
        mu = n1 / n2
        cosI = -(N * D).sum(1)
        cosT = np.sqrt(np.clip(1 - mu ** 2 * (1 - cosI ** 2), 0, None))
        D = mu * D + (mu * cosI - cosT)[:, None] * N
        D /= np.linalg.norm(D, axis=1)[:, None]
        n1 = n2
    return P[0, 1]


def paraxial_pupil_z():
    """Paraxial entrance-pupil position (distance from S1): the chief ray of a tiny field crosses the stop centre."""
    th = np.radians(0.01)
    y0 = 0.0
    for _ in range(30):                                   # Newton iteration on the start height
        P = np.array([[0.0, y0, -5.0]])
        D = np.array([[0.0, np.sin(th), np.cos(th)]])
        y0 -= _y_at_stop(P, D, WAVES_FDC[1])
    return -5.0 - y0 / np.tan(th)


ZEP = paraxial_pupil_z()


def hexapolar(rings):
    """Hexapolar pupil sampling as in the Zemax spot diagram (ring k holds 6k points)."""
    px, py = [0.0], [0.0]
    for k in range(1, rings + 1):
        n = 6 * k
        for j in range(n):
            a = 2 * np.pi * j / n
            px.append(k / rings * np.cos(a))
            py.append(k / rings * np.sin(a))
    return np.array(px), np.array(py)


def disk_uniform(n):
    """Area-uniform disk sampling (sunflower): smooth EE without edge-ring jumps."""
    k = np.arange(n) + 0.5
    r = np.sqrt(k / n)
    a = k * np.pi * (3 - np.sqrt(5))
    return r * np.cos(a), r * np.sin(a)


def spot(theta_deg, waves, rings=6, back_shift=0.0, uniform_n=None):
    """Spot points on the image plane [um] for a field angle. Rays start at the paraxial entrance pupil (no ray aiming)."""
    px, py = hexapolar(rings) if uniform_n is None else disk_uniform(uniform_n)
    th = np.radians(theta_deg)
    d0 = np.array([0.0, np.sin(th), np.cos(th)])
    pts = []
    for lam in waves:
        P0 = np.stack([px * EPD / 2, py * EPD / 2, np.full(len(px), ZEP)], 1)
        P, al = trace(P0, np.tile(d0, (len(px), 1)), lam, back_shift)
        pts.append(P[:, :2][al])
    return np.vstack(pts) * 1000.0


def rms_about_centroid(pts):
    c = pts.mean(0)
    return float(np.sqrt(((pts - c) ** 2).sum(1).mean()))


def ee_fraction(pts, center=None, radius=R_DET_UM):
    """Fraction of rays inside `radius`. center=None -> around the spot centroid; else around a fixed point (detector axis)."""
    c = pts.mean(0) if center is None else np.asarray(center)
    return float((np.sqrt(((pts - c) ** 2).sum(1)) <= radius).mean())


def build_ee_grid(path, dz_grid=None, pt_grid=None, n_rays=4000):
    """EE [%] vs focus error (rows) and pointing error (columns), 632.8 nm, detector fixed on axis."""
    dz_grid = np.round(np.arange(-0.60, 0.6001, 0.10), 3) if dz_grid is None else dz_grid
    pt_grid = np.round(np.arange(0.0, 0.8001, 0.05), 3) if pt_grid is None else pt_grid
    with open(path, "w") as f:
        f.write("defocus_mm," + ",".join(f"{a:.2f}" for a in pt_grid) + "\n")
        for s in dz_grid:
            vals = [ee_fraction(spot(a, [LASER_UM], uniform_n=n_rays, back_shift=s), center=[0.0, 0.0]) * 100
                    for a in pt_grid]
            f.write(f"{s:.3f}," + ",".join(f"{v:.3f}" for v in vals) + "\n")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    out.mkdir(parents=True, exist_ok=True)
    print("=== Validation against the Zemax spot report (hexapolar 6 rings, F/d/C) ===")
    for th, v in {0.0: 230.821, 7.0: 170.842, 14.0: 409.948}.items():
        print(f"  {th:4.1f} deg : ray-trace RMS = {rms_about_centroid(spot(th, WAVES_FDC, 6)):7.3f} um | Zemax = {v}")
    print("\n=== EE inside 400 um, area-uniform sampling, around the centroid ===")
    for label, waves in (("F/d/C polychromatic", WAVES_FDC), ("632.8 nm laser", [LASER_UM])):
        row = [ee_fraction(spot(th, waves, uniform_n=6000)) * 100 for th in (0.0, 7.0, 14.0)]
        print(f"  {label:20s}: 0 deg {row[0]:5.1f}% | 7 deg {row[1]:5.1f}% | 14 deg {row[2]:5.1f}%")
    print("\n=== Building ee_grid_632nm.csv (focus x pointing) ... ===")
    build_ee_grid(out / "ee_grid_632nm.csv")
    print(f"  -> {out / 'ee_grid_632nm.csv'}")
