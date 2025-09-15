from src import plotter
from src.classes.BsgModelBuilder import BsgModelBuilder
from src.classes.Params import Params


def main():
    STEPS = 14000
    params = Params(beta_th=0.0001, tau_th=15000, steps=STEPS)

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