# RE.py
from neuron import h
from base_neuron import BaseNeuron

def parse_swc_edges(path):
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
            nodes[nid] = (x, y, z, 2*r, pid)  # diam = 2r
    for cid, (x, y, z, d, pid) in nodes.items():
        if pid == -1 or pid not in nodes:
            continue
        px, py, pz, pd, _ = nodes[pid]
        edges.append((pid, cid, (px, py, pz, pd), (x, y, z, d)))
    roots = [nid for nid, (*_, pid) in nodes.items() if pid == -1]
    root = roots[0] if roots else min(nodes.keys())
    return root, nodes, edges


class Reticular(BaseNeuron):
    """
    nRT/RE cell using Traub-style mechanisms (Thalamocortical-master).
    Implements the conductances from nRT_template.hoc Level[1] (same as Level[2-3]).
    Applies them uniformly to all sections (soma + any SWC sections), as requested.
    """

    def __init__(
        self,
        pos=(0, 0, 0),
        params=None,
        morphology=None,      # .swc o .asc (opcional)
        nrnmech=None,         # nrnmech.dll / libnrnmech.so (opcional)
        spike_threshold_mV=-10.0,
        nseg=3,
    ):
        super().__init__(pos)
        params = params or {}

        morphology = params.get("morphology", morphology)
        nrnmech    = params.get("nrnmech", nrnmech)
        nseg       = params.get("nseg", nseg)

        # Carga mecanismos si se pasa ruta (no hardcode de Windows)
        if nrnmech:
            h.nrn_load_dll(nrnmech)

        # Secciones: por defecto soma (si no hay morfología)
        self.secs = [self.soma]
        self.add_recording_site("soma", self.soma)

        # Morfología 3D opcional
        if morphology:
            root, nodes, edges = parse_swc_edges(morphology)

            # elimina el soma “dummy” del BaseNeuron
            try:
                h.delete_section(sec=self.soma)
            except Exception:
                pass

            sec_to = {}

            # crea soma como sección raíz
            self.soma = h.Section(name="soma")
            self.secs = [self.soma]

            dx, dy, dz = map(float, pos)
            x0, y0, z0, d0, _ = nodes[root]
            h.pt3dclear(sec=self.soma)
            h.pt3dadd(x0 + dx, y0 + dy, z0 + dz, d0, sec=self.soma)
            h.pt3dadd(x0 + dx + 1e-6, y0 + dy, z0 + dz, d0, sec=self.soma)
            sec_to[root] = self.soma

            # crea una sección por arista y conecta
            for pid, cid, pxyz, cxyz in edges:
                if pid not in sec_to:
                    continue
                parent_sec = sec_to[pid]

                sec = h.Section(name=f"sec_{cid}")
                h.pt3dclear(sec=sec)
                px, py, pz, pd = pxyz
                cx, cy, cz, cd = cxyz
                h.pt3dadd(px + dx, py + dy, pz + dz, pd, sec=sec)
                h.pt3dadd(cx + dx, cy + dy, cz + dz, cd, sec=sec)

                sec.connect(parent_sec(1.0), 0.0)
                sec_to[cid] = sec
                self.secs.append(sec)

            self.add_recording_site("soma", self.soma)

        # ----------------------------
        # Traub nRT mechanisms: Level[1]
        # ----------------------------
        # Passive / axial
        g_pas = params.get("g_pas", 5e-05)   # Soma_Dendrites in template
        Ra    = params.get("Ra", 200)
        e_pas = params.get("e_pas", -75)
        # cad params
        beta_cad = params.get("beta_cad", 0.02)
        phi_cad  = params.get("phi_cad", 10400)

        # Conductances (Level[1] in nRT_template.hoc)
        gbar = {
            "naf2":         params.get("gbar_naf2", 0.06),
            "napf":         params.get("gbar_napf", 0.0006),
            "kdr_fs":       params.get("gbar_kdr_fs", 0.06),
            "kc":           params.get("gbar_kc", 0.01),
            "ka":           params.get("gbar_ka", 0.005),
            "km":           params.get("gbar_km", 0.0005),
            "k2":           params.get("gbar_k2", 0.0005),
            "kahp_slower":  params.get("gbar_kahp_slower", 0.0001),
            "cal":          params.get("gbar_cal", 0.0005),
            "cat_a":        params.get("gbar_cat_a", 5e-05),
            "ar":           params.get("gbar_ar", 2.5e-05),
        }

        # Apply to ALL sections (requested: “nos quedamos con el Level[] que más mecanismos tengan”)
        for sec in self.secs:
            sec.nseg = int(nseg)
            sec.Ra = Ra
            sec.insert("k_ion")
            sec.ek =  -100
            sec.insert("na_ion")
            sec.ena =   50
            sec.insert("ca_ion")
            sec.eca =   125

            # Passive
            sec.insert("pas")
            sec.g_pas = g_pas
            sec.e_pas = e_pas

            # Intrinsic channels (Traub)
            sec.insert("naf2");        sec.gbar_naf2 = gbar["naf2"]
            sec.insert("napf");        sec.gbar_napf = gbar["napf"]
            sec.insert("kdr_fs");      sec.gbar_kdr_fs = gbar["kdr_fs"]
            sec.insert("kc");          sec.gbar_kc = gbar["kc"]
            sec.insert("ka");          sec.gbar_ka = gbar["ka"]
            sec.insert("km");          sec.gbar_km = gbar["km"]
            sec.insert("k2");          sec.gbar_k2 = gbar["k2"]
            sec.insert("kahp_slower"); sec.gbar_kahp_slower = gbar["kahp_slower"]
            sec.insert("cal");         sec.gbar_cal = gbar["cal"]
            sec.insert("cat_a");       sec.gbar_cat_a = gbar["cat_a"]
            sec.insert("ar");          sec.gbar_ar = gbar["ar"]; sec.erev_ar = -40

            # Calcium dynamics
            sec.insert("cad")
            sec.beta_cad = beta_cad
            sec.phi_cad = phi_cad

        self.detect_spikes(threshold=float(spike_threshold_mV))

    def get_sections(self):
        return list(self.secs)