# base_neuron.py
# Clase base actualizada con grabación multi-sección

from neuron import h
import numpy as np

class BaseNeuron:
    def __init__(self, pos=(0.0, 0.0, 0.0)):
        self.pos = pos
        self.soma = h.Section(name='soma')
        self.sections = {'soma': self.soma}
        self.recordings = {}  # nombre_sección: Vector de voltaje
        self.t_vec = h.Vector()
        self.spike_times = h.Vector()
        self.netcon = None

        #self._configure_soma()
        self._setup_recording('soma', self.soma(0.5))

    def _configure_soma(self):
        L = 35
        diam = 20
        self.soma.L = L
        self.soma.diam = diam
        self.soma.nseg = 1



    def _setup_recording(self, name, location):
        """Registra el voltaje de una sección con nombre."""
        v_vec = h.Vector()
        v_vec.record(location._ref_v)
        self.recordings[f'v_{name}'] = v_vec
        if not self.t_vec.size():
            self.t_vec.record(h._ref_t)

    def add_recording_site(self, name: str, section_ref, location=0.5):
        """Permite a las subclases añadir secciones a grabar."""
        self.sections[name] = section_ref
        self._setup_recording(name, section_ref(location))

    def detect_spikes(self, threshold=-20):
        self.netcon = h.NetCon(self.soma(0.5)._ref_v, None, sec=self.soma)
        self.netcon.threshold = threshold
        self.netcon.record(self.spike_times)

    def add_synapse(self, loc=0.5, tau1=0.1, tau2=2.0, e=0.0):
        syn = h.Exp2Syn(self.soma(loc))
        syn.tau1 = tau1
        syn.tau2 = tau2
        syn.e = e
        return syn

    '''def set_position(self, x, y, z):
        self.pos = (x, y, z)
        self._configure_soma()'''

    def get_position(self):
        return self.pos


    def get_spike_times(self):
        return np.array(list(self.spike_times))

    def get_recordings(self):
        data = {k: np.array(v) for k, v in self.recordings.items()}
        data["t"] = np.array(self.t_vec)
        return data
