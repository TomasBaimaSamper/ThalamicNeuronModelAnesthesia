# v_network_all_sections.py
# Lee el .npz generado por sim_network.py y grafica Vm(t) de TODAS las secciones guardadas
# para una neurona concreta (p.ej. TC_0 o RE_0).
#
# Uso:
#   python v_network_all_sections.py                 # usa el último .npz y TC_0
#   python v_network_all_sections.py archivo.npz     # usa ese .npz y TC_0
#   python v_network_all_sections.py archivo.npz TC_3
#   python v_network_all_sections.py TC_7            # último .npz y esa neurona

import os
import sys
import re
import numpy as np
import matplotlib.pyplot as plt


def _resolve_results_dir():
    here = os.path.abspath(os.path.dirname(__file__))
    candidates = [
        os.path.join(here, "results", "tc_re_network"),
        os.path.join(here, "..", "results", "tc_re_network"),
    ]
    for p in candidates:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError("No se encontró results/tc_re_network.")


def _find_latest_npz(results_dir, prefix="sim_tc_re_"):
    files = [f for f in os.listdir(results_dir) if f.startswith(prefix) and f.endswith(".npz")]
    if not files:
        raise FileNotFoundError(f"No se encontró ningún .npz con prefijo '{prefix}' en: {results_dir}")
    return os.path.join(results_dir, sorted(files)[-1])


def _pick_time_key(npz, neuron_id):
    # preferencia: "<neuron_id>_t", si no, el primer *_t
    k = f"{neuron_id}_t"
    if k in npz.files:
        return k
    t_keys = [x for x in npz.files if x.endswith("_t")]
    if not t_keys:
        raise ValueError("No se encontró ningún vector de tiempo ('*_t') en el .npz.")
    return sorted(t_keys)[0]


def _sanitize_trace(t, v):
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    n = min(len(t), len(v))
    t = t[:n]
    v = v[:n]
    v[~np.isfinite(v)] = np.nan
    return t, v


def main():
    results_dir = _resolve_results_dir()

    arg1 = sys.argv[1] if len(sys.argv) >= 2 else None
    arg2 = sys.argv[2] if len(sys.argv) >= 3 else None

    # defaults
    npz_path = _find_latest_npz(results_dir)
    neuron_id = "TC_0"

    if arg1 is None:
        pass
    elif arg1.lower().endswith(".npz"):
        npz_path = os.path.abspath(arg1)
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(npz_path)
        if arg2 is not None:
            neuron_id = arg2
    else:
        # arg1 es neuron_id (TC_0, RE_3, etc.)
        neuron_id = arg1

    # validación neuron_id
    if not re.match(r"^(TC|RE)_\d+$", neuron_id):
        raise ValueError("neuron_id debe ser tipo 'TC_0' o 'RE_3'.")

    data = np.load(npz_path, allow_pickle=True)

    # Claves Vm de esa neurona: "<neuron_id>_v_<algo>"
    v_keys = [k for k in data.files if k.startswith(neuron_id + "_v_")]
    if not v_keys:
        raise ValueError(
            f"No hay trazas Vm por sección para {neuron_id} en el .npz.\n"
            "Esto solo funcionará si en la simulación guardaste Vm para cada sección "
            "(p.ej. claves tipo 'TC_0_v_dend1', 'TC_0_v_axon', etc.)."
        )

    # orden: soma primero si existe, luego el resto
    def order_key(k):
        return (0 if k.endswith("_v_soma") else 1, k)

    v_keys = sorted(v_keys, key=order_key)

    t_key = _pick_time_key(data, neuron_id)
    t_ref = data[t_key]

    plt.figure(figsize=(11, 6))
    for k in v_keys:
        t, v = _sanitize_trace(t_ref, data[k])
        plt.plot(t, v, linewidth=0.8)

    title = f"{neuron_id} | Vm(t) todas las secciones ({len(v_keys)} trazas) | {os.path.basename(npz_path)}"
    plt.title(title)
    plt.xlabel("Tiempo (ms)")
    plt.ylabel("V_m (mV)")
    plt.grid(False)

    # leyenda solo si no hay demasiadas
    if len(v_keys) <= 15:
        labels = [k.split(neuron_id + "_v_", 1)[1] for k in v_keys]
        plt.legend(labels, fontsize=8, loc="best")

    fig_dir = os.path.abspath(os.path.join(results_dir, "..", "figures", "V_traces_all_sections"))
    os.makedirs(fig_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(npz_path))[0]
    fig_path = os.path.join(fig_dir, f"V_all_sections_{neuron_id}_{base}.png")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.show()

    print(f"[✓] Archivo leído: {npz_path}")
    print(f"[✓] Figura guardada en: {fig_path}")


if __name__ == "__main__":
    main()