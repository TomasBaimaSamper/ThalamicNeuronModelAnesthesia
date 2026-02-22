# section_positions_tc_re_3d.py
# - Por defecto: grafica centros de TODAS las secciones (funcionalidad antigua).
# - Con --somas: grafica SOLO los somas.
#
# Uso:
#   python section_positions_tc_re_3d.py
#   python section_positions_tc_re_3d.py 10 10
#   python section_positions_tc_re_3d.py 10 10 --labels
#   python section_positions_tc_re_3d.py 10 10 --somas
#   python section_positions_tc_re_3d.py 10 10 --somas --labels

import os
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
from neuron import h

HERE = os.path.abspath(os.path.dirname(__file__))
DLL = os.path.join(HERE, "mechs", "nrnmech.dll")
if os.path.isfile(DLL):
    try:
        h.nrn_load_dll(DLL)
    except Exception:
        pass

from network import NetworkTCRE


def _sec_center_xyz_um(sec, cell=None):
    n = int(h.n3d(sec=sec))
    if n > 0:
        xs = [h.x3d(i, sec=sec) for i in range(n)]
        ys = [h.y3d(i, sec=sec) for i in range(n)]
        zs = [h.z3d(i, sec=sec) for i in range(n)]
        return (float(np.mean(xs)), float(np.mean(ys)), float(np.mean(zs)), n)

    # fallback 1: usar posición de la célula (si está disponible)
    if cell is not None and hasattr(cell, "get_position"):
        x, y, z = cell.get_position()
        return (float(x), float(y), float(z), 0)

    return (np.nan, np.nan, np.nan, 0)



def _iter_cells(net):
    for i, cell in enumerate(net.tc):
        yield "TC", i, cell
    for i, cell in enumerate(net.re):
        yield "RE", i, cell


def _parse_args(argv):
    n_tc = 500
    n_re = 500
    show_labels = False
    somas_only = True

    args = [a for a in argv[1:] if a.strip()]
    nums = [a for a in args if not a.startswith("--")]
    flags = [a for a in args if a.startswith("--")]

    if len(nums) >= 1:
        n_tc = int(nums[0])
    if len(nums) >= 2:
        n_re = int(nums[1])

    show_labels = ("--labels" in flags)
    somas_only = ("--somas" in flags)

    return n_tc, n_re, show_labels, somas_only


def _set_equal_aspect_3d(ax, x, y, z):
    x = np.asarray(x); y = np.asarray(y); z = np.asarray(z)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if not np.any(ok):
        return
    x = x[ok]; y = y[ok]; z = z[ok]

    xr = (np.min(x), np.max(x))
    yr = (np.min(y), np.max(y))
    zr = (np.min(z), np.max(z))

    xmid = 0.5 * (xr[0] + xr[1])
    ymid = 0.5 * (yr[0] + yr[1])
    zmid = 0.5 * (zr[0] + zr[1])

    max_range = max(xr[1] - xr[0], yr[1] - yr[0], zr[1] - zr[0])
    if max_range == 0:
        max_range = 1.0

    half = 0.5 * max_range
    ax.set_xlim(xmid - half, xmid + half)
    ax.set_ylim(ymid - half, ymid + half)
    ax.set_zlim(zmid - half, zmid + half)


def main():
    n_tc, n_re, show_labels, somas_only = _parse_args(sys.argv)

    net = NetworkTCRE(n_tc=n_tc, n_re=n_re, seed=1)

    rows = []
    for pop, idx, cell in _iter_cells(net):
        if somas_only:
            secs = [cell.soma]
        else:
            secs = cell.get_sections() if hasattr(cell, "get_sections") else [cell.soma]

        for sec in secs:
            x, y, z, n3d = _sec_center_xyz_um(sec, cell=cell)
            rows.append(
                dict(
                    population=pop,
                    neuron_index=idx,
                    section_name=sec.name(),
                    x_um=x,
                    y_um=y,
                    z_um=z,
                    n3d=n3d,
                    L_um=float(sec.L),
                )
            )

    out_dir = os.path.join(HERE, "results", "figures", "section_positions")
    os.makedirs(out_dir, exist_ok=True)

    suffix = "SOMAS" if somas_only else "ALLSECS"
    csv_path = os.path.join(out_dir, f"section_positions_{suffix}_TC{n_tc}_RE{n_re}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["population", "neuron_index", "section_name", "x_um", "y_um", "z_um", "n3d", "L_um"],
        )
        w.writeheader()
        for r in rows:
            w.writerow(r)

    x = np.array([r["x_um"] for r in rows], dtype=float)
    y = np.array([r["y_um"] for r in rows], dtype=float)
    z = np.array([r["z_um"] for r in rows], dtype=float)
    pop = np.array([r["population"] for r in rows])
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    '''for p in ["TC", "RE"]:
        m = ok & (pop == p)
        if np.any(m):
            ax.scatter(x[m], y[m], z[m], s=12 if somas_only else 8, depthshade=True, label=p)'''
    colors = {"TC": "tab:blue", "RE": "tab:orange"}  # TC azul, RE naranja
    for p in ["TC", "RE"]:
        m = ok & (pop == p)
        if np.any(m):
            ax.scatter(
                x[m], y[m], z[m],
                s=12 if somas_only else 8,
                depthshade=True,
                label=p,
                color=colors[p],
            )

    if show_labels:
        for r in rows:
            xi, yi, zi = float(r["x_um"]), float(r["y_um"]), float(r["z_um"])
            if not (np.isfinite(xi) and np.isfinite(yi) and np.isfinite(zi)):
                continue
            short_sec = r["section_name"].split(".")[-1]
            lab = f'{r["population"]}{r["neuron_index"]}:{short_sec}'
            ax.text(xi, yi, zi, lab, fontsize=7 if somas_only else 6)

    ax.set_title(f"Centros ({'solo somas' if somas_only else 'todas las secciones'}) | TC={n_tc}, RE={n_re}")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_zlabel("z (µm)")
    ax.legend()

    _set_equal_aspect_3d(ax, x, y, z)

    fig_path = os.path.join(out_dir, f"section_positions_3D_{suffix}_TC{n_tc}_RE{n_re}.png")
    plt.savefig(fig_path, dpi=200)
    plt.show()

    print(f"[✓] CSV: {csv_path}")
    print(f"[✓] PNG: {fig_path}")
    print(f"[i] Puntos: {int(np.sum(ok))} / {len(rows)}")


if __name__ == "__main__":
    main()