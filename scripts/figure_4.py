import numpy as np

from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.classes.Params import Params
from src.defaults import STEPS, GAIN, N
from src.utils import sensitivity_test, pca


def main():
    # Set specific seed val
    params = Params(seed=6)

    # Set the initial potential to 20 (for all neurons at time step 0)
    V_0 = np.ones(N) * 20

    """First run to find the modulation capacity"""
    # Instantiate the model
    model = (BsgModelBuilder(params)
                 .initial_potential(V_0)
                 .build())

    # Run simulation
    model.run_simulation()

    # Sensitivity test
    sensitivity, idx = sensitivity_test(model)

    # Visualise how the eigenvalues change
    plotter.speed_brake_cell_visual(model.W, idx)

    # Get the projections onto the principal axes
    components, _, _ = pca(model.R.T)

    # Set up storage
    results = []

    """Now run for each gain profile"""
    for gain_diff in [-.15, 0, .15]:
        # Define the gain
        g = GAIN * np.ones((N, STEPS))
        g[idx[0:int(0.1 * N)],:] -= gain_diff
        g[idx[-int(0.1 * N):],:] += gain_diff

        # Instantiate the model
        model = (BsgModelBuilder(params)
                    .initial_potential(V_0)
                    .gain(g)
                    .build())

        # Run simulation
        model.run_simulation()

        # Store each run
        results.append(model)

    # Plot results
    plotter.figure_4_b(results, components)


if __name__ == "__main__":
    main()