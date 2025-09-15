import numpy as np

from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.classes.Params import Params
from src.defaults import N


def main():
    STEPS = 14000
    I_0 = 20
    tau_I = 20000

    I_ext = np.zeros((N, STEPS))
    for t in range(STEPS):
        I_ext[:, t] = I_0 * np.exp(-t / tau_I)

    # Instantiate the Model
    model = (BsgModelBuilder(Params(steps=STEPS))
                .initial_potential(20)
                .external_drive(I_ext)
                .build()
    )

    # Run simulation
    model.run_simulation()

    plotter.figure_2(model)


if __name__ == "__main__":
    main()