from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.classes.Params import Params


def main():
    STEPS = 14000
    params = Params(g_inh=3.6, tau_Z=65000, steps=STEPS)

    # Instantiate the Model
    model = (BsgModelBuilder(params)
                .initial_potential(20)
                .build()
    )

    # Run simulation
    model.run_simulation()

    plotter.figure_2(model)


if __name__ == "__main__":
    main()