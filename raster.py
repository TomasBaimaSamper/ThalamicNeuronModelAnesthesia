# raster.py
# Lee el .npz generado por sim_network.py y grafica un raster de potenciales de acción
# para las dos poblaciones (TC en azul, RE en naranja) vs tiempo.
#
# Detección de spikes: cruce ascendente de umbral (por defecto 0 mV) con refractario.
#
# Uso:
#   python raster.py
#   python raster.py /ruta/al/archivo.npz
#   python raster.py 0              # umbral (mV)
#   python raster.py /ruta/al/archivo.npz 0
#   python raster.py /ruta/al/archivo.npz 0 2.0   # umbral (mV) y refractario (ms)
#   python raster.py /ruta/al/archivo.npz 0 2.0 50  # además limita a N neuronas por población
#
# Salida:
#   Guarda PNG en: figures/Raster/raster_tc_re_<base>.png

import os
import sys
import re
import numpy as np
import matplotlib.pyplot as plt


PREFIX = "sim_tc_re_"
RESULTS_SUBDIR = os.path.join("results", "tc_re_network")
FIG_SUBDIR = os.path.join("figures", "Raster")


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
    m = re.match(r"^(TC|RE)_(\d+)_v_soma$", key)
    return int(m.group(2)) if m else 10**9


def pick_time_key(npz):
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
    if np.any(bad):
        v = v.copy()
        v[bad] = np.nan
    return t, v


def detect_spikes(t_ms, v_mV, thr_mV=0.0, refrac_ms=2.0):
    """
    Devuelve tiempos de spikes (ms) como cruces ascendentes por umbral con refractario.
    """
    t_ms = np.asarray(t_ms, dtype=float)
    v_mV = np.asarray(v_mV, dtype=float)

    finite = np.isfinite(v_mV)
    if finite.sum() < 3:
        return np.array([], dtype=float)

    # Cruce ascendente: v[i-1] < thr && v[i] >= thr
    v0 = v_mV[:-1]
    v1 = v_mV[1:]
    t1 = t_ms[1:]

    ok = np.isfinite(v0) & np.isfinite(v1) & np.isfinite(t1)
    crossings = ok & (v0 < thr_mV) & (v1 >= thr_mV)
    idx = np.where(crossings)[0] + 1  # índices en t_ms/v_mV

    if idx.size == 0:
        return np.array([], dtype=float)

    spike_t = t_ms[idx]

    # Refractario
    if refrac_ms is None or refrac_ms <= 0:
        return spike_t

    kept = [spike_t[0]]
    last = spike_t[0]
    for ts in spike_t[1:]:
        if ts - last >= refrac_ms:
            kept.append(ts)
            last = ts
    return np.asarray(kept, dtype=float)


def parse_args(argv):
    """
    Retorna: (npz_path_or_None, thr_mV, refrac_ms, n_per_pop_or_None)
    """
    npz_path = None
    thr = 0.0
    refrac = 2.0
    n_per_pop = None

    args = argv[1:]
    if not args:
        return npz_path, thr, refrac, n_per_pop

    # Si el primer arg es .npz
    if args[0].lower().endswith(".npz"):
        npz_path = os.path.abspath(args[0])
        args = args[1:]

    if len(args) >= 1:
        thr = float(args[0])
    if len(args) >= 2:
        refrac = float(args[1])
    if len(args) >= 3:
        n_per_pop = int(args[2])
        n_per_pop = max(1, n_per_pop)

    return npz_path, thr, refrac, n_per_pop


def main():
    results_dir = resolve_results_dir()
    npz_arg, thr_mV, refrac_ms, n_per_pop = parse_args(sys.argv)

    if npz_arg is None:
        npz_path = find_latest_npz(results_dir)
    else:
        npz_path = npz_arg
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"No existe el fichero: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)

    v_keys = [k for k in data.files if k.endswith("_v_soma")]
    if not v_keys:
        raise ValueError("No se encontraron trazas de Vm en soma ('*_v_soma') en el archivo .npz.")

    tc_keys = sorted([k for k in v_keys if k.startswith("TC_")], key=idx_from_key)
    re_keys = sorted([k for k in v_keys if k.startswith("RE_")], key=idx_from_key)

    if not tc_keys and not re_keys:
        raise ValueError("No se encontraron claves 'TC_*_v_soma' ni 'RE_*_v_soma' en el .npz.")

    if n_per_pop is not None:
        tc_keys = tc_keys[: min(n_per_pop, len(tc_keys))]
        re_keys = re_keys[: min(n_per_pop, len(re_keys))]

    t_key = pick_time_key(data)
    t_ref = data[t_key]

    # Detectar spikes
    tc_spikes = []
    for k in tc_keys:
        t, v = sanitize_trace(t_ref, data[k])
        spk = detect_spikes(t, v, thr_mV=thr_mV, refrac_ms=refrac_ms)
        tc_spikes.append(spk)

    re_spikes = []
    for k in re_keys:
        t, v = sanitize_trace(t_ref, data[k])
        spk = detect_spikes(t, v, thr_mV=thr_mV, refrac_ms=refrac_ms)
        re_spikes.append(spk)

    # Plot raster (una sola figura, TC arriba, RE abajo)
    fig = plt.figure(figsize=(11, 6))
    ax = plt.gca()

    # Y positions: TC 0..nTC-1; RE nTC..nTC+nRE-1
    nTC = len(tc_spikes)
    nRE = len(re_spikes)

    # TC (azul)
    for i, spk_t in enumerate(tc_spikes):
        if spk_t.size:
            ax.vlines(spk_t, i - 0.4, i + 0.4)

    # RE (naranja), debajo de TC
    base = nTC
    for j, spk_t in enumerate(re_spikes):
        y = base + j
        if spk_t.size:
            ax.vlines(spk_t, y - 0.4, y + 0.4)

    # Colores: asignar después para no depender de defaults de matplotlib
    # (vlines devuelve LineCollection por llamada; ajustamos por rango de artistas)
    # Primera parte: nTC calls -> azul, resto -> naranja
    # Nota: cada vlines añade 1 colección
    collections = ax.collections
    # Se añaden sólo para neuronas con spikes; por eso recoloreamos por grupos reales
    # Recoloreamos usando el orden en que se añadieron: primero TC luego RE
    # Contamos cuántas colecciones TC se añadieron:
    tc_collections = 0
    for spk_t in tc_spikes:
        if spk_t.size:
            tc_collections += 1
    for c in collections[:tc_collections]:
        c.set_color("tab:blue")
        c.set_linewidth(0.8)
    for c in collections[tc_collections:]:
        c.set_color("tab:orange")
        c.set_linewidth(0.8)

    ax.set_xlabel("Tiempo (ms)")
    ax.set_ylabel("Neurona (índice)")
    ax.set_title(f"Raster TC (azul) y RE (naranja) | umbral={thr_mV:.2f} mV, refrac={refrac_ms:.2f} ms")
    ax.set_ylim(-1, nTC + nRE)
    ax.invert_yaxis()  # estilo típico de raster (opcional)

    # Separador visual entre poblaciones
    if nTC > 0 and nRE > 0:
        ax.axhline(nTC - 0.5, linewidth=1.0, alpha=0.4)

    # Guardar
    base_name = os.path.splitext(os.path.basename(npz_path))[0]
    fig_dir = os.path.abspath(os.path.join(results_dir, "..", FIG_SUBDIR))
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, f"raster_tc_re_{base_name}.png")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=220)
    plt.show()

    print(f"[✓] Archivo leído: {npz_path}")
    print(f"[✓] Figura guardada en: {fig_path}")
    print(f"[i] Neuronas: TC={len(tc_keys)} | RE={len(re_keys)}")


if __name__ == "__main__":
    main()