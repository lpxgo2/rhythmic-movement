import numpy as np


class BsgModel:
    """BSG Model simulator.
    """
    def __init__(self, params, W, I_ext, gain, V, rate_fn, R, U, I_inh, alpha):

        self.params = params
        self.W = W
        self.I_ext = I_ext
        self.gain = gain
        self.rate_fn = rate_fn
        self.V = V
        self.R = R
        self.U = U
        self.Z = I_inh
        self.D = np.ones((params.N, params.steps))
        self.alpha = alpha
        self.theta = np.zeros(params.steps)


    def run_simulation(self):
        """Integrate the network ODE forward in time."""
        self._simulate_dynamics()

    def _simulate_dynamics(self) -> None:
        """Simulate the model dynamics."""
        p = self.params
        np.random.seed(p.seed)

        dt_ms = 1.0
        N_E = 100

        for t in range(1, p.steps):
            Rprev = self.R[t - 1, :]

            # Global inhibitory feedback
            mean_rate = np.mean(self.R[t - 1, :])
            self.Z[:, t] = self.Z[:, t - 1] + (1 / p.tau_Z) * (-self.Z[:, t - 1] + mean_rate)
            I_inh = -p.g_inh * self.Z[:, t]

            # STD
            x_prev = self.D[:N_E, t - 1]
            dx_exc = (1.0 - x_prev) / p.tau_D - (p.U_SE * Rprev[:N_E] / 1000.0) * x_prev
            x_now = x_prev + dt_ms * dx_exc
            x_now = np.clip(x_now, 0.0, 1.0)
            self.D[:N_E, t] = x_now
            self.D[N_E:, t] = 1.0
            D_eff = np.ones_like(Rprev)
            D_eff[:N_E] = self.D[:N_E, t]
            R_eff = self.R[t - 1, :] * D_eff

            # Spike frequency adaptation
            I_adapt = -p.g_sfa * self.U[:, t - 1]

            # Threshold adaptation
            self.theta[t] = self.theta[t - 1] + 1 / p.tau_th * (-self.theta[t - 1]) + 1 * p.beta_th * np.mean(self.R[t - 1, :])
            theta_eff = p.threshold + self.theta[t]

            I_rec = self.W @ R_eff * self.alpha[t] # alpha = global weight scaling
            I_noise = np.random.normal(0, p.noise_var, p.N)
            I_tot = I_rec + I_adapt + I_noise + self.I_ext[:, t] + I_inh

            Vprev = self.V[:, t - 1]
            self.V[:, t] = Vprev + dt_ms / p.tau_V * (-Vprev + I_tot)
            self.R[t, :] = self.rate_fn(self.V[:, t], theta_eff, p.V_max, self.gain[:, t])

            # Spike frequency adaptation update
            Uprev = self.U[:, t - 1]
            self.U[:, t] = Uprev + dt_ms / p.tau_u * (-Uprev + Rprev)


