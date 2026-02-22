# TC.py
from neuron import h
from base_neuron import BaseNeuron
import os
import numpy as np
h.nrn_load_dll(r"C:\mechs\nrnmech.dll") 

def _nseg_dlambda(sec, freq_hz=100.0, d_lambda=0.1, min_nseg=1):
    """
    Regla d_lambda para discretización espacial.
    - freq_hz: frecuencia relevante (Hz), típico 100 Hz para spikes.
    - d_lambda: fracción de lambda (0.1 es estándar).
    - min_nseg: mínimo (usar 1 para soma puntual; 3 si quieres forzar resolución).
    """
    lam = float(h.lambda_f(freq_hz, sec=sec))  # en µm (NEURON)
    n = int((sec.L / (d_lambda * lam) + 0.999))  # ceil
    if n < min_nseg:
        n = min_nseg
    if n % 2 == 0:
        n += 1
    return n

def parse_swc_edges(path):
    # devuelve lista de (parent_id, child_id, parent_xyz_d, child_xyz_d)
    nodes = {}
    edges = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            nid, t, x, y, z, r, pid = line.split()[:7]
            nid = int(float(nid)); pid = int(float(pid))
            x, y, z, r = map(float, (x, y, z, r))
            nodes[nid] = (x, y, z, 2*r, pid)  # diam=2r
    for cid, (x, y, z, d, pid) in nodes.items():
        if pid == -1 or pid not in nodes:
            continue
        px, py, pz, pd, _ = nodes[pid]
        edges.append((pid, cid, (px,py,pz,pd), (x,y,z,d)))
    # raíz = nodo con pid=-1 (si existe)
    roots = [nid for nid, (*_, pid) in nodes.items() if pid == -1]
    root = roots[0] if roots else min(nodes.keys())
    return root, nodes, edges

class ThalamoCortical(BaseNeuron):
    def __init__(
        self,
        pos=(0, 0, 0),
        params=None, 
        morphology=None,          # .swc o .asc
        nrnmech=None,             # nrnmech.dll / libnrnmech.so (ya compilado)
        use_itGHK=True,           # True: itGHK ; False: IT
        insert_IM=False,          # añade IM.mod
        spike_threshold_mV=-10.0,
        nseg=3                    # si quieres, sube a 3-9 para dendritas
    ):
        super().__init__(pos)

        params = params or {}
        morphology = params.get("morphology", morphology)
        nrnmech    = params.get("nrnmech", nrnmech)
        use_itGHK  = params.get("use_itGHK", use_itGHK)
        insert_IM  = params.get("insert_IM", insert_IM)
        nseg       = params.get("nseg", nseg)

        if nrnmech:
            h.nrn_load_dll(nrnmech)

        # 1) Carga mecanismos compilados (1 línea)
        if nrnmech: h.nrn_load_dll(nrnmech)

        # 2) Importa morfología 3D si existe; si no, usa el soma del BaseNeuron
        self.secs = [self.soma]
        self.add_recording_site("soma", self.soma)

        # usa plantilla de puntos 3D si existe (evita Import3D por célula)
        

        if morphology:
            root, nodes, edges = parse_swc_edges(morphology)

            # borra el soma “dummy” creado por BaseNeuron y lo sustituye por SWC
            # (si no lo borras, se queda una sección suelta extra)
            try:
                h.delete_section(sec=self.soma)
            except Exception:
                pass

            # mapa de nodo->sección que llega a ese nodo
            sec_to = {}

            # crea soma como sección en el root
            self.soma = h.Section(name="soma")
            self.secs = [self.soma]

            dx, dy, dz = map(float, pos)
            x0, y0, z0, d0, _ = nodes[root]
            h.pt3dclear(sec=self.soma)
            h.pt3dadd(x0+dx, y0+dy, z0+dz, d0, sec=self.soma)
            h.pt3dadd(x0+dx+1e-6, y0+dy, z0+dz, d0, sec=self.soma)  # evita L=0
            sec_to[root] = self.soma

            # crea 1 sección por arista padre->hijo y conecta
            for pid, cid, pxyz, cxyz in edges:
                if pid not in sec_to:
                    continue
                parent_sec = sec_to[pid]

                sec = h.Section(name=f"sec_{cid}")
                h.pt3dclear(sec=sec)
                px,py,pz,pd = pxyz
                cx,cy,cz,cd = cxyz
                h.pt3dadd(px+dx, py+dy, pz+dz, pd, sec=sec)
                h.pt3dadd(cx+dx, cy+dy, cz+dz, cd, sec=sec)

                sec.connect(parent_sec(1.0), 0.0)
                sec_to[cid] = sec
                self.secs.append(sec)

            self.add_recording_site("soma", self.soma)

        # 3) Inserta mecanismos en TODAS las secciones
        
        for sec in self.secs:
            sec.nseg = int(nseg)

            sec.insert("pas")
            sec.g_pas = 3.79e-5
            sec.e_pas = -76.5

            sec.insert("hh2")
            sec.ena = 50
            sec.ek  = -100
            sec.vtraub_hh2 = -52
            sec.gnabar_hh2 = 0.01
            sec.gkbar_hh2  = 0.01

            # Ca-decay del zip: cadecay.mod (SUFFIX "cadecay")
            sec.insert("cadecay")
            sec.depth_cadecay = 0.1
            sec.kt_cadecay = 0
            sec.kd_cadecay = 1e-4
            sec.taur_cadecay = 5
            sec.cainf_cadecay = 2.4e-4

            # CaT: itGHK o IT
            if use_itGHK:
                sec.insert("itGHK")
                sec.shift_itGHK = -1
                sec.actshift_itGHK = 0
                sec.pcabar_itGHK = 8e-5
                h.qm_itGHK = 2.5
                h.qh_itGHK = 2.5
            else:
                sec.insert("it")
                sec.shift_it = 2
                sec.gcabar_it = 2e-4
                h.q10_it = 3

            if insert_IM:
                sec.insert("im")
                sec.gkbar_im = 7e-5  # si quieres el valor del cortical, cámbialo

            # Ca inicial (en una línea por sección)
            for seg in sec: seg.cai, seg.cao = 2.4e-4, 2.0

            sec.insert("htc")
            sec.gmax_htc    =  2e-05
            sec.shift_htc   =  0.0
            sec.Pc_htc      =  0.01
            sec.cac_htc     =  0.002
            sec.ginc_htc    =  2.0
            sec.k2_htc      =  0.0004
            sec.k4_htc      =  0.001
            sec.nca_htc     =  4.0
            sec.nexp_htc    =  1.0
            sec.taum_htc    =  20.0
            sec.exptemp_htc =  36.0
            # Xenon effect modifier:
            EnableXenon = True
            if EnableXenon:
                sec.gmax_htc    =  2e-05 * 0.5
                sec.shift_htc   =  - 10.0


        # 4) Spikes (en el soma real)
        self.detect_spikes(threshold=float(spike_threshold_mV))
        # 5) IClamp de fondo distribuido por área (TC)
        bg = (params or {}).get("bg_clamp", None)
        self.bg_clamps = []

        if bg and bg.get("enable", False):
            total_nA = float(bg.get("total_nA", 0.0))
            delay = float(bg.get("delay_ms", 0.0))
            dur = float(bg.get("dur_ms", 1e9))  # "casi infinito" para toda la simulación

            # área por sección (um2)
            sec_area = []
            for sec in self.secs:
                a = sum(h.area(seg.x, sec=sec) for seg in sec)  # um2
                sec_area.append(a)

            A = sum(sec_area)
            if A <= 0:
                raise RuntimeError("Área total de la morfología = 0 (no se puede distribuir IClamp).")

            # reparte corriente total proporcional a área
            ic = h.IClamp(self.soma(0.5))
            ic.delay = delay
            ic.dur   = dur
            ic.amp   = total_nA  # nA (toda la corriente en el soma)
            self.bg_clamps = [ic]

        # --- recordings: Vm en todas las secciones ---
        self._rec = {}
        self._rec["t"] = h.Vector().record(h._ref_t)

        def _safe(name: str) -> str:
            return name.replace("[", "_").replace("]", "_").replace(".", "_")

        for sec in self.secs:
            key = "v_" + _safe(sec.name().split(".")[-1])
            self._rec[key] = h.Vector().record(sec(0.5)._ref_v)
    def get_recordings(self):
        return {k: np.array(v) for k, v in self._rec.items()}
        

    def get_sections(self):
        return list(self.secs)