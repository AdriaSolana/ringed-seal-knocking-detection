import argparse

from src.classification_experiments import (
    SVMExperiment,
    MLPExperiment,
    CNNExperiment
)

EXPERIMENTS = {
    "svm": SVMExperiment,
    "mlp": MLPExperiment,
    "cnn": CNNExperiment,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=EXPERIMENTS.keys())
    args = parser.parse_args()

    experiment = EXPERIMENTS[args.experiment]()
    experiment.run()
    return


if __name__ == "__main__":
    main()