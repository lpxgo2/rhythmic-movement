import numpy as np

from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.classes.Params import Params
from src.defaults import STEPS, N


def main():
    # Set specific seed val
    params = Params(seed=3)

    # Set up storage
    results = []

    # Run a simulation for each of the gain values
    for g_const in [1.05, 1.1, 1.2]:
        # Define the gain
        g = g_const * np.ones((N, STEPS))

        # Instantiate the model
        model = (BsgModelBuilder(params)
                     .gain(g)
                     .build())

        # Run simulation
        model.run_simulation()

        # Store each run
        results.append(model)

    # Plot figures
    plotter.figure_3(results)


if __name__ == "__main__":
    main()