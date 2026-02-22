# LFP.py
# Calcula LFP en 10 posiciones a lo largo del eje z (electrodos alineados en z),
# usando los potenciales de membrana guardados en un .npz de sim_network.py.
#
# Implementa la misma ecuación que tu LFP.py de ejemplo:
#   I_ext = -(C_m * dV/dt)
#   Phi(r,t) = sum_k I_ext,k(t) / (4*pi*sigma*|r - r_k|)
# con C_m derivado del área de membrana (cilindro): area = pi*diam*L (um^2)
# y c_m = 1 uF/cm^2, convertida a uF con factor 1e-8.
# :contentReference[oaicite:0]{index=0}
#
# Notas:
# - Usa posiciones de cada sección a partir de arrays pt3d guardados en el npz:
#     <POP>_<i>_pt3d_soma, <POP>_<i>_pt3d_sec_<j>   con columnas [x,y,z,diam_um]
#   y longitudes/diámetros:
#     <POP>_<i>_L_soma, <POP>_<i>_diam_soma
#     <POP>_<i>_L_sec_<j>, <POP>_<i>_diam_sec_<j>
# - Vm:
#     <POP>_<i>_v_soma y/o <POP>_<i>_v_sec_<j>
# - Si RE no tiene Vm por sección (solo soma), contribuye solo con soma.
#
# Uso:
#   python LFP_zaxis_from_npz.py
#   python LFP_zaxis_from_npz.py /ruta/al/sim_tc_re_XXX.npz
#   python LFP_zaxis_from_npz.py /ruta/al/sim_tc_re_XXX.npz 10
#
# Salidas:
#   results/LFP_data/LFPz_<nombre>.npz   (t, z_positions_um, lfp_z_uv [10 x T])
#   results/figures/LFP/LFPz_<nombre>.png

import os
import sys
import re
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt


MM2UM = 1000.0


def find_latest_npz(directory, prefix="sim_tc_re_"):
    files = [f for f in os.listdir(directory) if f.endswith(".npz") and f.startswith(prefix)]
    if not files:
        raise FileNotFoundError(f"No .npz con prefijo '{prefix}' en: {directory}")
    files.sort(key=lambda f: os.path.getmtime(os.path.join(directory, f)), reverse=True)
    return os.path.join(directory, files[0])


def lowpass_filter(signal, fs_hz, cutoff_hz=120.0, order=4):
    nyq = 0.5 * fs_hz
    normal_cutoff = float(cutoff_hz) / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, signal)


def _pick_time_key(npz):
    if "TC_0_t" in npz.files:
        return "TC_0_t"
    t_keys = [k for k in npz.files if k.endswith("_t")]
    if not t_keys:
        raise ValueError("No se encontró ningún vector de tiempo ('*_t') en el .npz.")
    t_keys.sort()
    return t_keys[0]


def _center_from_pt3d(pt3d_arr):
    """
    pt3d_arr: Nx4 [x,y,z,diam] en um
    Devuelve centro (x,y,z) en um
    """
    a = np.asarray(pt3d_arr, dtype=float)
    if a.ndim != 2 or a.shape[1] < 3 or a.shape[0] == 0:
        return (np.nan, np.nan, np.nan)
    return (float(np.mean(a[:, 0])), float(np.mean(a[:, 1])), float(np.mean(a[:, 2])))


def _iter_voltage_sources_from_npz(data):
    """
    Itera todas las fuentes que tengan:
      - Vm: *_v_soma o *_v_sec_*
      - pt3d correspondiente: *_pt3d_soma o *_pt3d_sec_*
      - diam y L correspondientes: *_diam_* y *_L_*
    Devuelve dicts con:
      { "v": array, "pos": (x,y,z), "diam": float, "L": float, "key": str }
    """
    sources = []

    # Vm keys: TC_0_v_soma, TC_0_v_sec_2, RE_0_v_soma, ...
    v_keys = [k for k in data.files if re.match(r"^(TC|RE)_\d+_v_(soma|sec_\d+)$", k)]
    if not v_keys:
        raise ValueError("No se encontraron trazas Vm con patrón '<POP>_<i>_v_soma' o '_v_sec_<j>'.")

    for vk in v_keys:
        # parse
        m = re.match(r"^(TC|RE)_(\d+)_v_(soma|sec_\d+)$", vk)
        if not m:
            continue
        pop = m.group(1)
        i = m.group(2)
        sec_tag = m.group(3)  # 'soma' o 'sec_123'

        pt_key = f"{pop}_{i}_pt3d_{sec_tag}"
        diam_key = f"{pop}_{i}_diam_{sec_tag}"
        L_key = f"{pop}_{i}_L_{sec_tag}"

        if pt_key not in data.files or diam_key not in data.files or L_key not in data.files:
            # No hay geometría/propiedades para esa traza -> se ignora
            continue

        v = np.asarray(data[vk], dtype=float)
        pos = _center_from_pt3d(data[pt_key])
        diam = float(np.asarray(data[diam_key]).item())
        L = float(np.asarray(data[L_key]).item())

        # Ignora si posición no finita
        if not (np.isfinite(pos[0]) and np.isfinite(pos[1]) and np.isfinite(pos[2])):
            continue

        sources.append(
            dict(
                key=vk,
                v=v,
                pos=np.array(pos, dtype=float),
                diam=diam,
                L=L,
            )
        )

    if not sources:
        raise ValueError(
            "Se encontraron Vm pero ninguna tenía (pt3d, diam, L) correspondiente. "
            "Revisa que sim_network.py esté guardando *_pt3d_*, *_diam_* y *_L_*."
        )

    return sources

def _iter_soma_sources_from_npz(data):
    # requiere que sim_network.py guarde estas claves:
    #   TC_soma_pos_um (n_tc,3) y RE_soma_pos_um (n_re,3)
    if "TC_soma_pos_um" not in data.files or "RE_soma_pos_um" not in data.files:
        raise ValueError("Faltan TC_soma_pos_um / RE_soma_pos_um en el .npz (guárdalas en sim_network.py).")

    tc_pos = np.asarray(data["TC_soma_pos_um"], dtype=float)
    re_pos = np.asarray(data["RE_soma_pos_um"], dtype=float)

    sources = []

    # TC somas
    for i in range(tc_pos.shape[0]):
        vk = f"TC_{i}_v_soma"
        if vk not in data.files:
            continue
        v = np.asarray(data[vk], dtype=float)
        pos = tc_pos[i]
        if np.all(np.isfinite(pos)):
            sources.append(dict(key=vk, v=v, pos=pos))

    # RE somas
    for i in range(re_pos.shape[0]):
        vk = f"RE_{i}_v_soma"
        if vk not in data.files:
            continue
        v = np.asarray(data[vk], dtype=float)
        pos = re_pos[i]
        if np.all(np.isfinite(pos)):
            sources.append(dict(key=vk, v=v, pos=pos))

    if not sources:
        raise ValueError("No se encontraron trazas *_v_soma compatibles con las posiciones soma_pos_um.")
    return sources


def calcular_lfp_10z_postsim(
    data,
    n_electrodes=10,
    sigma=0.3,
    xy_mode="mean",  # "mean" o "zero" o "custom"
    xy_custom_um=(0.0, 0.0),
    z_span_mode="bbox",  # "bbox" o "custom"
    z_custom_um=None,  # array-like de longitud n_electrodes si z_span_mode="custom"
    base_offset_um=50.0,  # evita electrodo exactamente encima del centro del cable
    lowpass_hz=120.0,
    ):
        """
        Devuelve:
        t (ms), z_positions_um (n_electrodes,), lfp_uv (n_electrodes, T)
        """
        t_key = _pick_time_key(data)
        t = np.asarray(data[t_key], dtype=float)
        if len(t) < 2:
            raise ValueError("Vector de tiempo demasiado corto.")
        dt = float(t[1] - t[0])  # ms
        fs_hz = 1000.0 / dt

        #sources = _iter_voltage_sources_from_npz(data)
        sources = _iter_soma_sources_from_npz(data)

        # elegir (x,y) de la línea de electrodos
        positions = np.stack([s["pos"] for s in sources], axis=0)  # (Ns,3)
        if xy_mode == "mean":
            x0 = float(np.mean(positions[:, 0]))
            y0 = float(np.mean(positions[:, 1]))
        elif xy_mode == "zero":
            x0, y0 = 0.0, 0.0
        elif xy_mode == "custom":
            x0, y0 = float(xy_custom_um[0]), float(xy_custom_um[1])
        else:
            raise ValueError("xy_mode debe ser 'mean', 'zero' o 'custom'.")

        # z positions
        if z_span_mode == "bbox":
            zmin = float(np.min(positions[:, 2]))
            zmax = float(np.max(positions[:, 2]))
            if not np.isfinite(zmin) or not np.isfinite(zmax) or zmin == zmax:
                zmin, zmax = -200.0, 200.0
            # añade un pequeño offset para evitar r≈0
            z_positions = np.linspace(zmin - base_offset_um, zmax + base_offset_um, int(n_electrodes))
        elif z_span_mode == "custom":
            if z_custom_um is None:
                raise ValueError("z_custom_um es obligatorio si z_span_mode='custom'.")
            z_positions = np.asarray(z_custom_um, dtype=float).reshape(-1)
            if len(z_positions) != int(n_electrodes):
                raise ValueError("z_custom_um debe tener longitud n_electrodes.")
        else:
            raise ValueError("z_span_mode debe ser 'bbox' o 'custom'.")

        # precomputa C_m y posiciones de fuentes
        # area = pi * diam * L (um^2)
        # c_m = 1 uF/cm^2, C_m[uF] = c_m * area * 1e-8
        # --- precomputa C_m y posiciones de fuentes ---
        src_pos = np.stack([s["pos"] for s in sources], axis=0)  # (Ns,3)

        c_m = 1.0  # uF/cm^2

        if ("diam" in sources[0]) and ("L" in sources[0]):
            # modo morfología / secciones (tu versión antigua)
            src_Cm = np.array(
                [c_m * (np.pi * float(s["diam"]) * float(s["L"])) * 1e-8 for s in sources],
                dtype=float
            )  # uF
        else:
            # modo soma-only (sin pt3d): capacitancia efectiva constante por fuente
            C_eff_nF = 0.1  # AJUSTA: 0.05–0.5 nF típicamente según tamaño soma
            C_eff_uF = C_eff_nF * 1e-3  # nF -> uF
            src_Cm = np.full((len(sources),), C_eff_uF, dtype=float)

        # dV/dt (mV/ms) por fuente
        # np.gradient sobre eje tiempo
        # I_ext = -(C_m * dV/dt)  -> unidades: uF * (mV/ms) = nA (por consistencia práctica en NEURON)
        V = [s["v"] for s in sources]
        # alinear longitudes por seguridad
        T = len(t)
        V2 = []
        for v in V:
            v = np.asarray(v, dtype=float)
            if len(v) != T:
                n = min(len(v), T)
                v = v[:n]
            V2.append(v)
        T = min(len(v) for v in V2)
        t = t[:T]
        

        C_eff_nF=0.1  # por ejemplo 0.1 nF = 0.0001 uF (ajústalo)
        Ceff_uF = float(C_eff_nF) * 1e-3  # nF -> uF
        src_Cm = np.full((len(sources),), Ceff_uF, dtype=float)
        src_pos = np.stack([s["pos"] for s in sources], axis=0)

        dVdt = np.stack([np.gradient(v[:T], dt) for v in V2], axis=0)  # (Ns,T)
        Iext = -(src_Cm[:, None] * dVdt)  # (Ns,T)

        # LFP por electrodo (10,T)
        lfp = np.zeros((len(z_positions), T), dtype=float)

        # distancia r (um): |r_e - r_k|
        # electrodo en (x0,y0,z_i)
        for ei, z_e in enumerate(z_positions):
            r_e = np.array([x0, y0, float(z_e)], dtype=float)
            dist = np.linalg.norm(src_pos - r_e[None, :], axis=1) + 1e-6  # (Ns,)
            # suma: I/(4*pi*sigma*r)
            lfp[ei, :] = np.sum(Iext / (4.0 * np.pi * float(sigma) * dist[:, None]), axis=0)

        # filtrar (mismo estilo que tu ejemplo)
        if lowpass_hz is not None:
            for ei in range(lfp.shape[0]):
                lfp[ei, :] = lowpass_filter(lfp[ei, :], fs_hz, cutoff_hz=float(lowpass_hz))

        # convertir a uV (mismo factor del ejemplo: *1e6)
        lfp_uv = lfp * 1e6
        return t, z_positions, lfp_uv


def plot_lfp_stack(t, z_um, lfp_uv, out_png):
    plt.figure(figsize=(14, 5))
    # apilado con offset para visualización
    # offset = percentil para que no se solapen
    peak = np.nanpercentile(np.abs(lfp_uv), 99) if np.isfinite(lfp_uv).any() else 1.0
    offset = 2.5 * peak if peak > 0 else 1.0

    for i in range(lfp_uv.shape[0]):
        plt.plot(t, lfp_uv[i, :] + i * offset, linewidth=1.0)

    plt.title("LFP estimado en 10 posiciones a lo largo de z")
    plt.xlabel("Tiempo (ms)")
    plt.ylabel("Φ_LFP (µV) + offset")
    labels = [f"z={z_um[i]:.1f} µm" for i in range(len(z_um))]
    plt.yticks([i * offset for i in range(len(z_um))], labels)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()


def main():
    # localizar npz
    if len(sys.argv) >= 2 and sys.argv[1].lower().endswith(".npz"):
        npz_path = os.path.abspath(sys.argv[1])
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"No existe el fichero: {npz_path}")
        n_e = int(sys.argv[2]) if len(sys.argv) >= 3 else 10
    else:
        # intenta usar la estructura de tu proyecto: results/tc_re_network
        here = os.path.abspath(os.path.dirname(__file__))
        candidates = [
            os.path.join(here, "results", "tc_re_network"),
            os.path.join(here, "..", "results", "tc_re_network"),
        ]
        results_dir = None
        for p in candidates:
            if os.path.isdir(p):
                results_dir = p
                break
        if results_dir is None:
            raise FileNotFoundError("No se encontró results/tc_re_network (pasa la ruta .npz como argumento).")
        npz_path = find_latest_npz(results_dir)
        n_e = 10

    data = np.load(npz_path, allow_pickle=True)

    t, z_um, lfp_uv = calcular_lfp_10z_postsim(
        data,
        n_electrodes=n_e,
        sigma=0.3,
        xy_mode="mean",
        z_span_mode="bbox",
        base_offset_um=50.0,
        lowpass_hz=120.0,
    )

    # guardar
    base = os.path.splitext(os.path.basename(npz_path))[0]
    out_data_dir = os.path.join("results", "LFP_data")
    os.makedirs(out_data_dir, exist_ok=True)
    out_npz = os.path.join(out_data_dir, f"LFPz_{base}.npz")
    np.savez_compressed(out_npz, t=t, z_positions_um=z_um, lfp_z_uv=lfp_uv)

    out_fig_dir = os.path.join("results", "figures", "LFP")
    os.makedirs(out_fig_dir, exist_ok=True)
    out_png = os.path.join(out_fig_dir, f"LFPz_{base}.png")

    plot_lfp_stack(t, z_um, lfp_uv, out_png)

    print(f"[✓] NPZ leído: {npz_path}")
    print(f"[✓] LFP guardado: {out_npz}")
    print(f"[✓] Figura guardada: {out_png}")
    print(f"[i] Electrodos: {len(z_um)} | Fuentes usadas: {lfp_uv.shape[1]} muestras")


if __name__ == "__main__":
    main()