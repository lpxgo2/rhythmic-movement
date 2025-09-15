import numpy as np

from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.classes.Params import Params


def main():
    STEPS = 14000
    params = Params(steps=STEPS)

    alpha_0 = 1
    tau_alpha = 40000
    alpha = np.exp(-np.arange(STEPS) / tau_alpha) * alpha_0

    # Instantiate the Model
    model = (BsgModelBuilder(params)
                .initial_potential(20)
                .weight_scaling(alpha)
                .build()
    )

    # Run simulation
    model.run_simulation()

    plotter.figure_2(model)


if __name__ == "__main__":
    main()