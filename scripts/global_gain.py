import numpy as np

from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.classes.Params import Params
from src.defaults import N


def main():
    STEPS = 14000
    t = np.arange(STEPS)

    g0 = 1.2
    g_inf = 0
    tau_g = 50000
    g_t = g_inf + (g0 - g_inf) * np.exp(-t / tau_g)
    g = np.tile(g_t, (N, 1))

    # build and run model
    model = (BsgModelBuilder(Params(steps=STEPS, seed=1))
                .initial_potential(20)
                .wiring(wiring_seed=1)
                .gain(g)
                .build()
    )

    model.run_simulation()

    plotter.figure_2(model)

if __name__ == "__main__":
    main()