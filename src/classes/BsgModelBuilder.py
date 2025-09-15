import numpy as np

from src.classes.BsgModel import BsgModel
from src.classes.Params import Params
from src.utils import firing_rate_with_relu, firing_rate_with_sig, firing_rate_with_tanh


FIRING_FUNCS = {
    "tanh":    firing_rate_with_tanh,
    "sigmoid": firing_rate_with_sig,
    "relu":    firing_rate_with_relu,
}

"""
===========================
BSG Model Builder Class
===========================
"""
class BsgModelBuilder:
    def __init__(
        self,
        params: Params = None,
        oscillatory: bool = True,
        wiring_seed: int = 1,
        exc_val: int = None,
        wiring_scale: float = 1.0,
        drive: np.ndarray = None,
        gain: np.ndarray = None,
        V_0: np.ndarray = None,
        U_0: np.ndarray = None,
        transfer_func: str = "tanh",
        inh_drive: np.ndarray = None,
        scale: np.ndarray = None
    ):
        """
        Initialise the builder with optional overrides for model configuration.
        """
        # store overrides or defaults
        self._params = params or Params()
        self._oscillatory = oscillatory
        self._wiring_seed = wiring_seed
        self._exc_val = exc_val if exc_val is not None else self._params.N // 2
        self._wiring_scale = wiring_scale
        self._drive = drive
        self._g = gain
        self._V_0 = V_0
        self._U_0 = U_0
        self._transfer_func = transfer_func
        self._inh_drive = inh_drive
        self._scale = scale

        # Initialise components with stored settings
        self._build_gain()
        self._build_wiring()
        self._build_external_drive()
        self._build_initial_potential()
        self._choose_firing_rate_func()

        # Use V_0 to set the initial firing rate
        self._build_initial_firing_rate()

        # Spike frequency adaptation
        self._build_initial_adaptation()

        # Inhibition drive
        self._build_inhibition_drive()

        # Weight scaling
        self._build_weight_scaling()


    def wiring(
        self,
        oscillatory = None,
        wiring_seed = None,
        val = None,
        wiring_scale = None
    ):
        """Allows the wiring to be played with."""
        self._oscillatory = oscillatory if oscillatory is not None else self._oscillatory
        self._wiring_seed = wiring_seed if wiring_seed is not None else self._wiring_seed
        self._exc_val = val if val is not None else self._exc_val
        self._wiring_scale = wiring_scale if wiring_scale is not None else self._wiring_scale
        self._build_wiring()
        return self


    def _build_wiring(self):
        """Generate weight matrix."""
        rng = np.random.default_rng(self._wiring_seed)

        max_attempts = 200
        for _ in range(max_attempts):
            W = self._construct_weight_matrix(rng)
            eigs = np.linalg.eigvals(W)
            idx = eigs.real.argmax()
            imag_max = eigs[idx].imag
            if self._oscillatory or (not self._oscillatory and imag_max < 1e-6):
                self._W = W * self._wiring_scale
                return
        raise RuntimeError("Failed to generate wiring.")


    def _construct_weight_matrix(self, rng):
        """Construct one instance of the connectivity matrix."""
        N, C, r = self._params.N, self._params.C, self._params.exc_ratio
        K = int(round(C * N))
        n_exc = int(round(r * K))
        n_inh = K - n_exc
        w_e = 1 / np.sqrt(N * C * (1 - C))
        w_i = - (n_exc * w_e) / n_inh

        W = np.zeros((N, N))
        for i in range(N):
            exc_idx = rng.choice(np.arange(self._exc_val), size=n_exc, replace=False)
            inh_idx = rng.choice(np.arange(self._exc_val, N), size=n_inh, replace=False)
            W[i, exc_idx] = w_e
            W[i, inh_idx] = w_i
        return W

    def _construct_weight_matrix_balanced(self, rng):
        """Construct one instance of the balanced connectivity matrix"""
        N, C, p = self._params.N, self._params.C, self._params.exc_ratio
        K = int(round(C * N))
        n_exc = int(round(p * K))
        n_inh = K - n_exc

        denom = np.sqrt(N * C * (1.0 - C))
        w_e = np.sqrt((1.0 - p) / (p)) / denom
        w_i = -np.sqrt((p) / (1.0 - p)) / denom

        W = np.zeros((N, N))
        nE = int(round(p * N))
        exc_pool = np.arange(nE)
        inh_pool = np.arange(nE, N)

        for i in range(N):
            exc_idx = rng.choice(exc_pool, size=n_exc, replace=False)
            inh_idx = rng.choice(inh_pool, size=n_inh, replace=False)
            W[i, exc_idx] = w_e
            W[i, inh_idx] = w_i
        return W

    def initial_potential(self, V_0):
        """Override initial membrane potential."""
        self._V_0 = V_0
        self._build_initial_potential()
        return self


    def _build_initial_potential(self):
        """Initialise membrane potential."""
        self._V = np.zeros((self._params.N, self._params.steps))
        self._V[:, 0] = self._V_0 if self._V_0 is not None else np.zeros(self._params.N)


    def _build_initial_firing_rate(self):
        """Compute initial firing rate from V_0."""
        self._R = np.zeros((self._params.steps, self._params.N))
        self._R[0, :] = self._firing_rate_func(
            self._V[:, 0],
            self._params.threshold,
            self._params.V_max,
            self._gain[:, 0]
        )


    def initial_adaptation(self, U_0):
        """Override initial spike-frequency adaptation."""
        self._U_0 = U_0
        self._build_initial_adaptation()
        return self


    def _build_initial_adaptation(self):
        """Initialise spike-frequency adaptation variable."""
        self._U = np.zeros((self._params.N, self._params.steps))
        self._U[:, 0] = self._U_0 if self._U_0 is not None else np.zeros(self._params.N)


    def external_drive(self, drive):
        """Override external drive matrix."""
        self._drive = drive
        self._build_external_drive()
        return self


    def _build_external_drive(self):
        """Set external drive matrix."""
        if self._drive is None:
            self._I_e = np.ones((self._params.N, self._params.steps)) * self._params.I_e
        else:
            self._I_e = self._drive


    def inhibition_drive(self, drive):
        """Override inhibition drive matrix."""
        self._inh_drive = drive
        self._build_inhibition_drive()
        return self


    def _build_inhibition_drive(self):
        """Set inhibition drive matrix."""
        if self._inh_drive is None:
            self._I_inh = np.zeros((self._params.N, self._params.steps))
        else:
            self._I_inh = self._inh_drive


    def weight_scaling(self, scale):
        """Override weight scaling."""
        self._scale = scale
        self._build_weight_scaling()
        return self


    def _build_weight_scaling(self):
        """Set weight scaling."""
        if self._scale is None:
            self._alpha = np.ones(self._params.steps)
        else:
            self._alpha = self._scale


    def gain(self, g):
        """Override gain matrix."""
        self._g = g
        self._build_gain()
        return self


    def _build_gain(self):
        """Set gain matrix."""
        if self._g is None:
            self._gain = 1.2 * np.ones((self._params.N, self._params.steps))
        else:
            self._gain = self._g


    def transfer_function(self, func):
        self._transfer_func = func
        self._choose_firing_rate_func()
        return self


    def _choose_firing_rate_func(self):
        """Pick transfer function by name."""
        try:
            self._firing_rate_func = FIRING_FUNCS[self._transfer_func]
        except KeyError:
            raise ValueError(f"Unknown transfer function {self._transfer_func!r}")


    def build(self) -> BsgModel:
        """Assemble and return the configured BsgModel."""
        self._build_initial_firing_rate()
        return BsgModel(
            self._params,
            self._W,
            self._I_e,
            self._gain,
            self._V,
            self._firing_rate_func,
            self._R,
            self._U,
            self._I_inh,
            self._alpha
        )
