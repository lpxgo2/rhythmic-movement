import numpy as np

from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.defaults import STEPS, STIM_START, STIM_STOP, I_E, N


def main():
    # Set external drive matrix
    I_e = np.zeros((N, STEPS))
    I_e[:, STIM_START:STIM_STOP] = I_E

    # Instantiate the Model
    model = (BsgModelBuilder()
                .external_drive(I_e)
                .build())

    # Run simulation
    model.run_simulation()

    # Plot figures
    plotter.figure_2(model)


if __name__ == "__main__":
    main()