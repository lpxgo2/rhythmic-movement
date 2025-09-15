from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.classes.Params import Params


def main():
    STEPS = 14000
    params = Params(U_SE = 0.002, tau_D=15000, steps=STEPS)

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