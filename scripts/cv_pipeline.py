import argparse
from dotenv import load_dotenv
import os

from src.classification_experiments import (
    SVMExperiment,
    MLPExperiment,
    CNNExperiment
)
from src.cross_validation import NestedCV
from src.data_loading import load_params

EXPERIMENTS = {
    "svm": SVMExperiment,
    "mlp": MLPExperiment,
    "cnn": CNNExperiment,
}

PARAMS_PATH_MAP = {
    "svm": "SVM_CV_PARAMS_PATH",
    "mlp": "MLP_CV_PARAMS_PATH",
    "cnn": "CNN_CV_PARAMS_PATH",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=EXPERIMENTS.keys())
    args = parser.parse_args()

    experiment = EXPERIMENTS[args.experiment]
    load_dotenv()
    params_path = os.environ.get(PARAMS_PATH_MAP[args.experiment])
    params = load_params(params_path)

    cv = NestedCV(
        class_exp=experiment,
        flat_hparams=params["hparams"],
        n_outer=params["n_outer"],
        n_inner=params["n_inner"],
        val_size=params["val_split"],
        save_path=params["save_path"],
        random_state=params["seed"]
    )
    cv.run()
    return


if __name__ == "__main__":
    main()