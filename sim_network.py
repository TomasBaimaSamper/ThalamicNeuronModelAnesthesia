# sim_network.py
# Ejecuta la simulación de la red TC–RE y guarda resultados en .npz (voltajes, tiempos, spikes, geometría pt3d).

import os
import sys
import time
import json
import numpy as np
from datetime import datetime
from neuron import h
from pathlib import Path; from neuron import h; h.nrn_load_dll(str(next(Path(__file__).resolve().parent.rglob("nrnmech.dll"))))
h.nrn_load_dll(r"C:\mechs\nrnmech.dll") 
from network import NetworkTCRE

t0 = time.perf_counter()

def _sec_pt3d(sec):
    n = int(h.n3d(sec=sec))
    if n < 2:
        return np.empty((0, 4), dtype=float)
    pts = np.zeros((n, 4), dtype=float)
    for i in range(n):
        pts[i, 0] = h.x3d(i, sec=sec)
        pts[i, 1] = h.y3d(i, sec=sec)
        pts[i, 2] = h.z3d(i, sec=sec)
        pts[i, 3] = h.diam3d(i, sec=sec)
    return pts


def registrar_neurona(cell, label):
    data = {}
    # Trazas
    rec = cell.get_recordings()
    for k, v in rec.items():
        data[k] = v

    # Spikes / posición / tipo
    data["spike_times"] = cell.get_spike_times()
    data["position"] = np.array(cell.get_position(), dtype=float)
    data["neuron_type"] = label

    # Geometría por sección
    if hasattr(cell, "get_sections"):
        secs = cell.get_sections()
    else:
        # BaseNeuron guarda secciones en cell.sections
        secs = list(getattr(cell, "sections", {}).values())

    for sec in secs:
        sec_name = sec.name().split(".")[-1]
        data[f"diam_{sec_name}"] = float(sec.diam)
        data[f"L_{sec_name}"] = float(sec.L)
        data[f"pt3d_{sec_name}"] = _sec_pt3d(sec)

    return data


def main():
    # Runtime NEURON
    h.load_file("stdrun.hoc")

    cfg = dict(
        dt=0.1,
        tstop=1000.0*10,
        v_init=-65.0,
        celsius=36.0,
        seed=1,
        n_tc=50,
        n_re=50,
        # Drive externo mínimo para evitar red silenciosa (ajustable a 0)
        clamp=dict(enable=True, amp_nA=0.5, delay_ms=100.0, dur_ms=800.0, target="TC"),
    )

    h.dt = cfg["dt"]
    h.tstop = cfg["tstop"]
    h.v_init = cfg["v_init"]
    #h.celsius = cfg["celsius"]

    # Salida
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "results", "tc_re_network"))
    os.makedirs(out_dir, exist_ok=True)

    # Red
    net = NetworkTCRE(n_tc=cfg["n_tc"], n_re=cfg["n_re"], seed=cfg["seed"])

    # Estímulo: IClamp en soma para TC (por defecto)
    clamps = []
    if cfg["clamp"]["enable"]:
        if cfg["clamp"]["target"].upper() == "TC":
            targets = net.tc
        elif cfg["clamp"]["target"].upper() == "RE":
            targets = net.re
        else:
            targets = []

        for cell in targets:
            ic = h.IClamp(cell.soma(0.5))
            ic.delay = cfg["clamp"]["delay_ms"]
            ic.dur = cfg["clamp"]["dur_ms"]
            ic.amp = cfg["clamp"]["amp_nA"]
            clamps.append(ic)

    # Simulación
    h.finitialize(h.v_init)
    h.continuerun(h.tstop)

    # Recolección
    all_data = {}
    for i, cell in enumerate(net.tc):
        all_data[f"TC_{i}"] = registrar_neurona(cell, f"TC_{i}")
    for i, cell in enumerate(net.re):
        all_data[f"RE_{i}"] = registrar_neurona(cell, f"RE_{i}")

    # Flatten para npz
    flat = {}
    for neuron_id, d in all_data.items():
        for k, v in d.items():
            flat[f"{neuron_id}_{k}"] = v
            # --- Posiciones de somas (arrays compactos para LFP) ---
        flat["TC_soma_pos_um"] = np.stack([np.array(cell.get_position(), dtype=float) for cell in net.tc], axis=0)
        flat["RE_soma_pos_um"] = np.stack([np.array(cell.get_position(), dtype=float) for cell in net.re], axis=0)

    # Metadatos (como string)
    meta = dict(cfg=cfg, syn_params=net.syn_params)
    flat["__meta_json__"] = np.array(json.dumps(meta), dtype=object)

    fname = f"sim_tc_re_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
    fpath = os.path.join(out_dir, fname)
    np.savez_compressed(fpath, **flat)

    print(f"[✓] Simulación completada. Datos guardados en: {fpath}")
    t1 = time.perf_counter()

    sim_wall_s = t1 - t0
    print(f"[i] Tiempo real de simulación (wall-clock): {sim_wall_s:.3f} s")




if __name__ == "__main__":
    main()