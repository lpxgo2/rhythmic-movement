from dataclasses import dataclass
from src.defaults import *


@dataclass
class Params:
    N: int = N
    steps: int = STEPS
    I_e: int = I_E
    tau_V: int = TAU_V
    threshold: float = THRESHOLD
    V_max:int = V_MAX
    gain: float = GAIN
    stim_start:int = STIM_START
    stim_stop:int = STIM_STOP
    seed:int = SEED
    C:float = C
    exc_ratio:float = EXC_RATIO
    g_sfa:float = G_SFA
    tau_u:int = TAU_U
    g_inh:float = G_INH
    tau_Z:int = TAU_Z
    tau_D:float = TAU_D
    U_SE:float = U_SE
    tau_th:float = TAU_TH
    beta_th:float = BETA_TH
    noise_var:float = NOISE_VAR