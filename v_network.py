# v_tc_re_network.py
# Lee el .npz generado por sim_network.py y grafica Vm (soma) vs tiempo para TC y RE.
# - Soporta: último fichero automáticamente o ruta explícita.
# - Soporta: superponer N neuronas por población (o todas si no se especifica).
# - Maneja inf/nan en Vm (los convierte a nan para evitar autoscale patológico).
#
# Uso:
#   python v_tc_re_network.py
#   python v_tc_re_network.py /ruta/al/archivo.npz
#   python v_tc_re_network.py 5
#   python v_tc_re_network.py /ruta/al/archivo.npz 5

import os
import sys
import re
import numpy as np
import matplotlib.pyplot as plt


PREFIX = "sim_tc_re_"
RESULTS_SUBDIR = os.path.join("results", "tc_re_network")
FIG_SUBDIR = os.path.join("figures", "V_traces")


def resolve_results_dir():
    here = os.path.abspath(os.path.dirname(__file__))
    candidates = [
        os.path.join(here, RESULTS_SUBDIR),
        os.path.join(here, "..", RESULTS_SUBDIR),
    ]
    for p in candidates:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(
        f"No se encontró el directorio '{RESULTS_SUBDIR}' ni en el directorio del script ni en el padre."
    )


def find_latest_npz(results_dir, prefix=PREFIX):
    files = [f for f in os.listdir(results_dir) if f.startswith(prefix) and f.endswith(".npz")]
    if not files:
        raise FileNotFoundError(f"No se encontró ningún .npz con prefijo '{prefix}' en: {results_dir}")
    files.sort()
    return os.path.join(results_dir, files[-1])


def idx_from_key(key: str) -> int:
    # Espera 'TC_12_v_soma' o 'RE_3_v_soma'
    m = re.match(r"^(TC|RE)_(\d+)_v_soma$", key)
    return int(m.group(2)) if m else 10**9


def pick_time_key(npz):
    # Preferencia: TC_0_t, si no existe, primer *_t
    if "TC_0_t" in npz.files:
        return "TC_0_t"
    t_keys = [k for k in npz.files if k.endswith("_t")]
    if not t_keys:
        raise ValueError("No se encontró ningún vector de tiempo ('*_t') en el archivo .npz.")
    t_keys.sort()
    return t_keys[0]


def sanitize_trace(t, v):
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)

    n = min(len(t), len(v))
    t = t[:n]
    v = v[:n]

    bad = ~np.isfinite(v)
    first_bad_t = None
    if np.any(bad):
        first_bad = int(np.argmax(bad))
        first_bad_t = float(t[first_bad])
        v[bad] = np.nan

    finite = np.isfinite(v)
    finite_frac = float(np.mean(finite)) if len(v) else 0.0
    return t, v, first_bad_t, finite_frac


def parse_args(argv):
    """
    Retorna: (npz_path_or_None, n_overlay_or_None)
      - npz_path_or_None: None => usar último en results_dir
      - n_overlay_or_None: None => todas
    """
    if len(argv) <= 1:
        return None, None

    a1 = argv[1]
    if a1.lower().endswith(".npz"):
        npz_path = os.path.abspath(a1)
        n_overlay = None
        if len(argv) >= 3:
            n_overlay = int(argv[2])
        return npz_path, n_overlay

    # si no es .npz, se interpreta como n_overlay
    n_overlay = int(a1)
    return None, n_overlay


def main():
    results_dir = resolve_results_dir()
    npz_arg, n_overlay = parse_args(sys.argv)

    if npz_arg is None:
        npz_path = find_latest_npz(results_dir)
    else:
        npz_path = npz_arg
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"No existe el fichero: {npz_path}")

    if n_overlay is not None:
        n_overlay = max(1, int(n_overlay))

    data = np.load(npz_path, allow_pickle=True)

    # Claves Vm soma
    v_keys = [k for k in data.files if k.endswith("_v_soma")]
    if not v_keys:
        raise ValueError("No se encontraron trazas de Vm en soma ('*_v_soma') en el archivo .npz.")

    tc_keys = sorted([k for k in v_keys if k.startswith("TC_")], key=idx_from_key)
    re_keys = sorted([k for k in v_keys if k.startswith("RE_")], key=idx_from_key)

    if not tc_keys and not re_keys:
        raise ValueError("No se encontraron claves 'TC_*_v_soma' ni 'RE_*_v_soma' en el .npz.")

    # Tiempo de referencia
    t_key = pick_time_key(data)
    t_ref = data[t_key]

    # Selección de trazas
    tc_sel = tc_keys if n_overlay is None else tc_keys[: min(n_overlay, len(tc_keys))]
    re_sel = re_keys if n_overlay is None else re_keys[: min(n_overlay, len(re_keys))]

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax_tc, ax_re = axes

    bad_report = {}

    # TC
    for k in tc_sel:
        t, v, first_bad_t, finite_frac = sanitize_trace(t_ref, data[k])
        ax_tc.plot(t, v, linewidth=1.0)
        if first_bad_t is not None and k not in bad_report:
            bad_report[k] = (first_bad_t, finite_frac)
    ax_tc.set_ylabel("TC: V_m soma (mV)")
    ax_tc.set_title(f"TC (n={len(tc_sel)})")
    ax_tc.grid(False)

    # RE
    for k in re_sel:
        t, v, first_bad_t, finite_frac = sanitize_trace(t_ref, data[k])
        ax_re.plot(t, v, linewidth=1.0)
        if first_bad_t is not None and k not in bad_report:
            bad_report[k] = (first_bad_t, finite_frac)
    ax_re.set_ylabel("RE: V_m soma (mV)")
    ax_re.set_title(f"RE (n={len(re_sel)})")
    ax_re.grid(False)
    ax_re.set_xlabel("Tiempo (ms)")

    base = os.path.splitext(os.path.basename(npz_path))[0]
    plt.suptitle(f"Membrane potential (soma) | {base}")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    fig_dir = os.path.abspath(os.path.join(results_dir, "..", FIG_SUBDIR))
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, f"V_traces_tc_re_{base}.png")
    plt.savefig(fig_path, dpi=200)
    plt.show()

    print(f"[✓] Archivo leído: {npz_path}")
    print(f"[✓] Figura guardada en: {fig_path}")

    if bad_report:
        keys_show = list(bad_report.keys())[:6]
        print("[!] inf/nan detectados en Vm (enmascarados como nan para graficar). Resumen:")
        for k in keys_show:
            tb, frac = bad_report[k]
            print(f"    - {k}: primer no-finito en t≈{tb:.3f} ms | fracción finita≈{frac:.4f}")
        if len(bad_report) > len(keys_show):
            print(f"    ... ({len(bad_report) - len(keys_show)} trazas adicionales con no-finitos)")


if __name__ == "__main__":
    main()