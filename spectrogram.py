# spectrogram.py
# Calcula y grafica el espectrograma del LFP PROMEDIO de todos los electrodos virtuales.
# - Lee por defecto el último results/LFP_data/LFPz_*.npz (generado por tu LFP.py)
# - También puedes pasar una ruta .npz (LFPz_*.npz) por variable en el propio archivo.
#
# Mantiene el “estilo” del repositorio del artículo (Welch/FFT tipo pwelch) usando:
#   nfft = 2^(nextpow2(nsamp-1)-1)  y ventana ~ nfft/8  (similar a CalcPower.m del repo)
# pero además permite MÁS resolución temporal bajando la ventana (win_ms).
#
# Salidas:
#   results/figures/LFP/SPEC_<base>.png
#   results/LFP_data/SPEC_<base>.npz   (t_spec_s, f_hz, Sxx_db)

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, get_window, welch


def _nextpow2(n: int) -> int:
    n = int(max(1, n))
    return int(np.ceil(np.log2(n)))


def _find_latest_lfp_npz():
    here = os.path.abspath(os.path.dirname(__file__))
    candidates = [
        os.path.join(here, "results", "LFP_data", "LFPz_*.npz"),
        os.path.join(here, "..", "results", "LFP_data", "LFPz_*.npz"),
    ]
    files = []
    for pat in candidates:
        files.extend(glob.glob(pat))
    if not files:
        raise FileNotFoundError(
            "No encuentro results/LFP_data/LFPz_*.npz. Ejecuta primero tu LFP.py o indica un path."
        )
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def _load_lfpz(npz_path: str):
    d = np.load(npz_path, allow_pickle=True)
    if "t" not in d.files or "lfp_z_uv" not in d.files:
        raise ValueError("El NPZ debe contener 't' y 'lfp_z_uv' (salida de tu LFP.py).")
    t_ms = np.asarray(d["t"], dtype=float)          # (T,)
    lfp_uv = np.asarray(d["lfp_z_uv"], dtype=float) # (Ne, T)
    if lfp_uv.ndim != 2:
        raise ValueError("'lfp_z_uv' debe ser 2D: (n_electrodos, T).")
    # promedio sobre electrodos
    lfp_mean_uv = np.nanmean(lfp_uv, axis=0)
    return t_ms, lfp_mean_uv


def compute_spectrogram(
    t_ms,
    x_uv,
    fmax_hz=150.0,
    win_ms=None,
    overlap=0.70,
    window_type="hann",
    detrend="constant",
):
    """
    Si win_ms=None:
      - usa parámetros "tipo artículo" (CalcPower.m): nfft ~ 2^(nextpow2(N-1)-1) y ventana ~ nfft/8.
    Si win_ms se define (p.ej. 250 ms):
      - fuerza ventana temporal corta => mayor resolución temporal (a costa de resolución en frecuencia).
    """
    t_ms = np.asarray(t_ms, dtype=float)
    x_uv = np.asarray(x_uv, dtype=float)

    if len(t_ms) < 4:
        raise ValueError("Señal demasiado corta.")

    dt_ms = float(t_ms[1] - t_ms[0])
    fs_hz = 1000.0 / dt_ms

    # NFFT estilo CalcPower.m (repositorio del artículo)
    nsamp = len(x_uv)
    nfft_article = 2 ** (_nextpow2(nsamp - 1) - 1)
    nfft_article = int(max(256, nfft_article))

    if win_ms is None:
        nperseg = 2 ** (_nextpow2(nfft_article - 1) - 3)  # ~ nfft/8 (CalcPower.m)
        nperseg = int(max(64, min(nperseg, nsamp)))
        nfft = int(max(nperseg, nfft_article))
    else:
        nperseg = int(round((float(win_ms) / 1000.0) * fs_hz))
        nperseg = int(max(32, min(nperseg, nsamp)))
        # nfft >= nperseg (potencia de 2 para FFT “limpia”)
        nfft = 2 ** _nextpow2(nperseg)

    noverlap = int(round(float(overlap) * nperseg))
    noverlap = int(min(max(0, noverlap), nperseg - 1))

    win = get_window(window_type, nperseg, fftbins=True)

    # spectrogram devuelve densidad de potencia (V^2/Hz) si scaling='density'
    f, t_s, Sxx = spectrogram(
        x_uv,
        fs=fs_hz,
        window=win,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=detrend,
        scaling="density",
        mode="psd",
    )

    # recorta frecuencia
    keep = (f >= 0) & (f <= float(fmax_hz))
    f = f[keep]
    Sxx = Sxx[keep, :]

    # dB
    eps = 1e-20
    #Sxx_db = 10.0 * np.log10(Sxx + eps)
    Sxx_db = Sxx
    return f, t_s, Sxx_db, dict(fs_hz=fs_hz, nperseg=nperseg, noverlap=noverlap, nfft=nfft)


def plot_and_save(npz_in, f, t_s, Sxx_db, info):
    here = os.path.abspath(os.path.dirname(__file__))
    fig_dir = os.path.join(here, "results", "figures", "LFP")
    data_dir = os.path.join(here, "results", "LFP_data")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(npz_in))[0].replace("LFPz_", "")
    out_png = os.path.join(fig_dir, f"SPEC_{base}.png")
    out_npz = os.path.join(data_dir, f"SPEC_{base}.npz")

    plt.figure(figsize=(12, 5))
    # pcolormesh: t en segundos
    # --- colormap + rango robusto ---

    


    cmap = "jet" #"plasma" #"magma"   # alternativas buenas: "viridis", "inferno"
    vmin = float(np.nanpercentile(Sxx_db, 5))
    vmax = float(np.nanpercentile(Sxx_db, 99))

    SPEC_VMIN = 0.0
    SPEC_VMAX = 0.35

    im = plt.pcolormesh(t_s, f, Sxx_db, shading="auto", cmap = cmap,
                        vmin=SPEC_VMIN, vmax=SPEC_VMAX)
    cbar = plt.colorbar(im)
    cbar.set_label("PSD (µV²/Hz)")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(
        f"Average LFP Spectrogram (electrodes) | "
        f"win={info['nperseg']} samp, ov={info['noverlap']} samp, nfft={info['nfft']}"
    )

    plt.ylim(0, np.max(f) if len(f) else 150)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()

    np.savez_compressed(out_npz, f_hz=f, t_spec_s=t_s, Sxx_db=Sxx_db, info=np.array(str(info), dtype=object))

    print(f"[✓] Entrada: {npz_in}")
    print(f"[✓] PNG: {out_png}")
    print(f"[✓] NPZ: {out_npz}")


def main():
    # ---- CONFIG “DENTRO DEL ARCHIVO” (sin cmd) ----
    # Si lo dejas en None, coge el último LFPz_*.npz
    NPZ_PATH = None  # p.ej. r"C:\...\results\LFP_data\LFPz_sim_tc_re_XXXX.npz"

    # Espectrograma:
    FMAX_HZ = 50.0 #/3

    # Para MÁS resolución temporal: baja WIN_MS (p.ej. 200–400 ms).
    # Si quieres “tipo artículo”: WIN_MS = None.
    WIN_MS = None #250.0

    # Overlap alto => más resolución temporal efectiva (0.85–0.95 típico)
    OVERLAP = 0.50+0.2+0.29

    WINDOW_TYPE = "hann"
    # ----------------------------------------------

    npz_in = NPZ_PATH if NPZ_PATH is not None else _find_latest_lfp_npz()
    t_ms, lfp_mean_uv = _load_lfpz(npz_in)

    f, t_s, Sxx_db, info = compute_spectrogram(
        t_ms,
        lfp_mean_uv,
        fmax_hz=FMAX_HZ,
        win_ms=WIN_MS,
        overlap=OVERLAP,
        window_type=WINDOW_TYPE,
        detrend="constant",
    )

    plot_and_save(npz_in, f, t_s, Sxx_db, info)

    plot_fft_welch(npz_in, t_ms, lfp_mean_uv, fmax_hz=FMAX_HZ,
               nperseg=info["nperseg"], noverlap=info["noverlap"], window_type=WINDOW_TYPE)

def plot_fft_welch(npz_in, t_ms, x_uv, fmax_hz=150.0, nperseg=None, noverlap=None, window_type="hann"):
    t_ms = np.asarray(t_ms, dtype=float)
    x_uv = np.asarray(x_uv, dtype=float)

    dt_ms = float(t_ms[1] - t_ms[0])
    fs_hz = 1000.0 / dt_ms

    # Si no se pasa, reutiliza el mismo nperseg/noverlap del espectrograma (recomendado)
    if nperseg is None:
        nperseg = min(4096, len(x_uv))
    if noverlap is None:
        noverlap = int(0.7 * nperseg)

    win = get_window(window_type, int(nperseg), fftbins=True)

    f, Pxx = welch(
        x_uv,
        fs=fs_hz,
        window=win,
        nperseg=int(nperseg),
        noverlap=int(noverlap),
        detrend="constant",
        scaling="density",   # => µV²/Hz
    )

    keep = (f >= 0) & (f <= float(fmax_hz))
    f = f[keep]
    Pxx = Pxx[keep]

    # Guardado y plot
    here = os.path.abspath(os.path.dirname(__file__))
    fig_dir = os.path.join(here, "results", "figures", "LFP")
    os.makedirs(fig_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(npz_in))[0].replace("LFPz_", "")
    out_png = os.path.join(fig_dir, f"FFT_{base}.png")

    plt.figure(figsize=(4, 4))
    plt.plot(f, Pxx, linewidth=1.2)
    plt.ylim(0.0, 0.12)   # <-- AÑADIR AQUÍ
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (µV²/Hz)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (µV²/Hz)")
    plt.title(f"Average LFP Spectrum (Welch) | nperseg={nperseg}, ov={noverlap}")
    plt.xlim(0, np.max(f) if len(f) else fmax_hz)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()

    print(f"[✓] FFT/Welch PNG: {out_png}")


if __name__ == "__main__":
    main()