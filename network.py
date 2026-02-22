# network.py
# Red TC–RE:
# - TC (excitatoria) -> RE (AMPA, Exp2Syn) all-to-all
# - RE (inhibitoria) -> TC (GABA_A, Exp2Syn) all-to-all
# - RE (inhibitoria) -> RE (GABA_A, Exp2Syn) all-to-all

from neuron import h
import numpy as np
from TC import ThalamoCortical
from RE import Reticular

''''def load_swc_points(path):
    h.load_file("import3d.hoc")
    r = h.Import3d_SWC_read()
    r.input(path.replace("\\", "/"))
    h.Import3d_GUI(r, 0).instantiate(None)
    secs = list(h.allsec())
    pts = []
    for sec in secs:
        n = int(h.n3d(sec=sec))
        pts.append([(h.x3d(i, sec=sec), h.y3d(i, sec=sec), h.z3d(i, sec=sec), h.diam3d(i, sec=sec)) for i in range(n)])
    return pts'''

def distance_based_delay(pre_pos, post_pos, conduction_velocity_mm_per_ms=0.5, base_delay_ms=0.5):
    """
    Delay simple basado en distancia.
    pre_pos, post_pos: (x,y,z) en µm
    conduction_velocity_mm_per_ms: mm/ms (= m/s)
    """
    d_um = np.linalg.norm(np.array(pre_pos, dtype=float) - np.array(post_pos, dtype=float))
    d_mm = d_um / 1000.0
    return float(base_delay_ms + d_mm / float(conduction_velocity_mm_per_ms))


def _lognormal_from_mean_std(mean_lin, std_lin):
    if mean_lin <= 0:
        raise ValueError("mean_lin debe ser > 0")
    if std_lin < 0:
        raise ValueError("std_lin debe ser >= 0")
    if std_lin == 0:
        return np.log(mean_lin), 0.0
    sigma_ln = np.sqrt(np.log(1.0 + (std_lin / mean_lin) ** 2))
    mu_ln = np.log(mean_lin) - 0.5 * sigma_ln ** 2
    return mu_ln, sigma_ln




class NetworkTCRE:
    def __init__(self, n_tc=1, n_re=1, seed=1, tc_params=None, re_params=None, syn_params=None, anesthesia_params=None, noise_params=None):
        self.n_tc = int(n_tc)
        self.n_re = int(n_re)
        self.seed = int(seed)

        if tc_params is None:
            tc_params = dict(
                morphology=r"morph\jy180425_A_idB.CNG.swc",
                nseg=3,
                # opcional si quieres cargar mecanismos desde ruta:
                # nrnmech=r"mechs\nrnmech.dll",
            )

        tc_params = dict(tc_params)  # copia para no mutar el dict externo
        tc_params["bg_clamp"] = dict(enable=True, total_nA=0.0005, delay_ms=0.0, dur_ms=1e9)

        if re_params is None:
            re_params = dict(
                morphology=r"morph\Iavarone_Hill_jy180406_B_idC.CNG.swc",
                nseg=3,
            )

        self.rng = np.random.default_rng(self.seed)

        tc_params["morphology"] = False #r"morph\jy180425_A_idB.CNG.swc" #False
        re_params["morphology"] = False #r"morph\Iavarone_Hill_jy180406_B_idC.CNG.swc" #False

        # Generación de posiciones de poblaciones neuronales:
        # centros (µm)
        tc_center = np.array([0.0, 0.0, 0.0], dtype=float)
        re_center = np.array([0.0, 0.0, 200.0], dtype=float)

        # dispersión (desviación estándar por eje, µm)
        tc_sigma = np.array([1000.0, 1000.0, 500.0], dtype=float)
        re_sigma = np.array([1000.0, 1000.0, 500.0], dtype=float)

        # muestreo gaussiano (independiente por eje)
        tc_pos = self.rng.normal(loc=tc_center, scale=tc_sigma, size=(self.n_tc, 3))
        re_pos = self.rng.normal(loc=re_center, scale=re_sigma, size=(self.n_re, 3))

        self.tc = [ThalamoCortical(pos=tuple(tc_pos[i]), params=tc_params) for i in range(self.n_tc)]
        self.re = [Reticular(pos=tuple(re_pos[i]), params=re_params) for i in range(self.n_re)]

        #self.tc = [ThalamoCortical(pos=(i * 20.0, 0.0, 0.0), params=tc_params) for i in range(self.n_tc)]
        #self.re = [Reticular(pos=(i * 20.0, 0.0, 200.0), params=re_params) for i in range(self.n_re)]

        self.syn_params = self._default_syn_params()
        if syn_params is not None:
            # syn_params esperado: dict con entradas "TC_to_RE", "RE_to_TC", "RE_to_RE"
            self.syn_params.update(syn_params)
        # ---- Propofol/anesthesia (modify GABAA en g y tau) ----
        self.anesthesia = dict(
            enable=False,
            gaba_g_mult=4.0,     # 2.0 low-dose, 3.0 high-dose
            gaba_tau_mult=4.0,   # 2.0 low-dose, 3.0 high-dose
        )
        if anesthesia_params:
            self.anesthesia.update(anesthesia_params)

        # ----- Xenon anesthesia ----; adicionalemnte cambiar en TC Reducción de amplitud de Ih ≈ 33.4 ± 12.2%; Desplazamiento de V1/2 (half-activation) hacia potenciales más negativos: de −98.8 ± 1.6 mV a −108.0 ± 4.2 mV (≈ −9 mV).
        self.xenon = dict(
            enable=True,
            exc_g_mult=0.5,       # <1 reduce excitación (proxy NMDA↓)
            exc_tau_mult=1.5,     # opcional
            inh_g_mult=1,       # opcional
            inh_tau_mult=1,     # opcional
            drive_rate_mult=1,  # <1 reduce Poisson drive
            drive_w_mult=1.0,
            drive_corr_mult=1.0,  # opcional: <1 reduce componente compartida
        )

        # ---- Estocasticidad de estíumulo de fondo ----
        self.noise = dict(
            enable_delay_jitter=True,
            delay_jitter_ms=0.1,          # sd del jitter
            min_delay_ms=0.1,             # para truncar

            enable_poisson_drive=True,   # drive cortical (UP-state style)
            drive_target="TC",            # "TC" o "RE"
            drive_rate_hz=12,           # la bibliografía dice 12 Hz
            drive_weight_uS=0.2*10,         # peso por evento (ajustar)
            drive_tau1=0.4,
            drive_tau2=4.0,
            drive_e_mV=0.0,
        )
        if noise_params:
            self.noise.update(noise_params)

        self.connections = []  # (NetCon, Syn)
        self._apply_anesthesia_to_syn_params() #propofol
        self._apply_xenon_to_params()          #xenon
        self._add_poisson_drive()
        self._build_connectivity()

    @staticmethod
    # Soplata et al. 2017 / Ching 2010 validated parameters
    def _default_syn_params():
        return dict(
            # Exp2Syn: tau1, tau2 (ms), e (mV), weight (µS aprox), delay
            TC_to_RE=dict(  # AMPA
                tau1=0.2, tau2=2.0, e=0.0,
                weight_mean=0.8, weight_std=0.05,      #
                base_delay=0.5, conduction_velocity=0.5,
                netcon_threshold=-20.0
            ),
            RE_to_TC=dict(
                tau1=0.5, tau2=7.0, e=-75.0,
                weight_mean=0.069, weight_std=0.015,
                base_delay=0.5, conduction_velocity=0.5,
                netcon_threshold=-20.0
            ),
            RE_to_RE=dict(
                tau1=0.5, tau2=7.0, e=-75.0,
                weight_mean=0.069, weight_std=0.01,
                base_delay=0.5, conduction_velocity=0.5,
                netcon_threshold=-20.0
            ),
        )

    def _connect_all_to_all(self, pre_pop, post_pop, cfg):
        mu_ln, sigma_ln = _lognormal_from_mean_std(cfg["weight_mean"], cfg["weight_std"])

        # Escalado simple por tamaño de población presináptica (evita crecimiento lineal del input total)
        scale = 1.0 / max(1, len(pre_pop))

        for pre in pre_pop:
            for post in post_pop:
                syn = h.Exp2Syn(post.soma(0.5))
                syn.tau1 = cfg["tau1"]
                syn.tau2 = cfg["tau2"]
                syn.e = cfg["e"]

                nc = h.NetCon(pre.soma(0.5)._ref_v, syn, sec=pre.soma)
                #nc.threshold = cfg["netcon_threshold"]

                w = float(self.rng.lognormal(mean=mu_ln, sigma=sigma_ln) * scale)
                d = distance_based_delay(
                    pre.get_position(),
                    post.get_position(),
                    conduction_velocity_mm_per_ms=cfg["conduction_velocity"],
                    base_delay_ms=cfg["base_delay"],
                )
                # jitter estocástico del delay
                if self.noise.get("enable_delay_jitter", True):
                    d += float(self.rng.normal(0.0, float(self.noise["delay_jitter_ms"])))
                    d = max(float(self.noise["min_delay_ms"]), d)

                nc.weight[0] = w
                nc.delay = d

                self.connections.append((nc, syn))
    def _apply_anesthesia_to_syn_params(self): # Propofol
        if not self.anesthesia.get("enable", False):
            return
        g_mult = float(self.anesthesia.get("gaba_g_mult", 1.0))
        t_mult = float(self.anesthesia.get("gaba_tau_mult", 1.0))
        for key in ("RE_to_TC", "RE_to_RE"):
            cfg = self.syn_params[key]
            cfg["weight_mean"] *= g_mult
            cfg["weight_std"]  *= g_mult
            cfg["tau1"]        *= t_mult
            cfg["tau2"]        *= t_mult
            
    def _apply_xenon_to_params(self):
        if not self.xenon.get("enable", False):
            return

        eg = float(self.xenon.get("exc_g_mult", 1.0))
        et = float(self.xenon.get("exc_tau_mult", 1.0))
        ig = float(self.xenon.get("inh_g_mult", 1.0))
        it = float(self.xenon.get("inh_tau_mult", 1.0))

        # excitación TC->RE
        self.syn_params["TC_to_RE"]["weight_mean"] *= eg
        self.syn_params["TC_to_RE"]["weight_std"]  *= eg
        self.syn_params["TC_to_RE"]["tau1"]        *= et
        self.syn_params["TC_to_RE"]["tau2"]        *= et

        # inhibición RE->TC y RE->RE (si quieres)
        for k in ("RE_to_TC", "RE_to_RE"):
            self.syn_params[k]["weight_mean"] *= ig
            self.syn_params[k]["weight_std"]  *= ig
            self.syn_params[k]["tau1"]        *= it
            self.syn_params[k]["tau2"]        *= it

        # Poisson drive
        if hasattr(self, "noise_params"):
            rm = float(self.xenon.get("drive_rate_mult", 1.0))
            wm = float(self.xenon.get("drive_w_mult", 1.0))
            cm = float(self.xenon.get("drive_corr_mult", 1.0))
            for p in ("TC", "RE"):
                if p in self.noise_params:
                    self.noise_params[p]["rate_hz"] *= rm
                    self.noise_params[p]["g_mean"]  *= wm
                    self.noise_params[p]["g_std"]   *= wm
                    if "shared_prob" in self.noise_params[p]:
                        self.noise_params[p]["shared_prob"] *= cm
    def _build_connectivity(self):
        self._connect_all_to_all(self.tc, self.re, self.syn_params["TC_to_RE"])
        self._connect_all_to_all(self.re, self.tc, self.syn_params["RE_to_TC"])
        self._connect_all_to_all(self.re, self.re, self.syn_params["RE_to_RE"])
    def _add_poisson_drive(self):
        if not self.noise.get("enable_poisson_drive", False):
            return

        target = str(self.noise.get("drive_target", "TC")).upper()
        cells = self.tc if target == "TC" else self.re

        self.drive = []  # guardar referencias

        rate_hz = float(self.noise.get("drive_rate_hz", 12.0))
        interval_ms = 1000.0 / max(rate_hz, 1e-9)

        for cell in cells:
            syn = h.Exp2Syn(cell.soma(0.5))
            syn.tau1 = float(self.noise.get("drive_tau1", 0.2))
            syn.tau2 = float(self.noise.get("drive_tau2", 2.0))
            syn.e    = float(self.noise.get("drive_e_mV", 0.0))

            ns = h.NetStim()
            ns.number = 1e9
            ns.start  = 0.0
            ns.interval = interval_ms
            ns.noise = 1  # Poisson

            nc = h.NetCon(ns, syn)
            nc.weight[0] = float(self.noise.get("drive_weight_uS", 0.02))
            nc.delay = 0.0

            self.drive.append((ns, syn, nc))