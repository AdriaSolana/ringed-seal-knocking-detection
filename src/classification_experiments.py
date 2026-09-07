from abc import ABC, abstractmethod
from collections.abc import Iterator
from datetime import datetime
from dotenv import load_dotenv
import gc
import numpy as np
import os
from pathlib import Path
import pickle
import torch
import yaml

from src.cross_validation import build_hparam_grid, remove_redundant_configs
from src.data_loading import (
    load_knocks_noise, 
    load_knocks_noise_prr_feats, 
    load_soundfiles,
    load_params
)
from src.evaluation import compute_rtf, draw_losses, evaluate
from src.feature_extraction import compute_spectrograms, compute_signal_prr_feats
from src.hparams import Hparams, DNNHparams, SVMHparams
from src.models import CNN, FCNN, Model, SVM, TrainableBinaryClassifier
from src.normalization import (
    compute_feats_mean_std,
    compute_specs_mean_std,
    normalize,
    remove_dc_offset,
)
from src.utils import float_representer, get_train_val_test, get_train_val_test_by_group, log, summarize_split


# BASE CLASS
class ClassificationExperiment(ABC):
    data_path: str
    seed: int
    X: np.ndarray
    y: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    groups: np.ndarray
    mean: float | np.ndarray
    std: float | np.ndarray
    model: Model
    params: dict
    hparams: Hparams
    results: dict
    save_path: Path
    results_path: Path
    model_save_path: Path
    params_save_path: Path

    def __init__(self):
        self.results = {}

    def run(self):
        self.set_parameters()
        self.set_hparams()

        print(f"[{datetime.now():%d/%m/%Y %H:%M:%S}] Loading data...")
        self.load_data()
        print(f"Loaded {int(self.y.sum())} knocks and {int(-np.sum(self.y - 1))} noise events.")

        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Preprocessing data...")
        self.preprocess_data()

        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Making train / val / test splits...")
        self.split_data()
        print("Data breakdown:")
        summarize_split("Train", self.y_train)
        summarize_split("Validation", self.y_val)
        summarize_split("Test", self.y_test)

        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Normalizing data...")
        self.normalize_data()
        self.prepare_data_dims()

        hparams_dict = self.params.get("hparams")
        if hparams_dict:
            print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Tuning hyperparamters...")
            self.tune_hparams(hparams_dict)

        else:
            print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Building and fitting model...")
            self.build_model()
            self.fit_model()

        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Predicting and evaluating splits...")
        self.evaluate_all()

        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Computing RTF over 100 samples...")
        pipeline = lambda path: self.inference_pipeline(path)
        rtf_mean, rtf_std = compute_rtf(self.data_path, pipeline)
        self.results["rtf"] = {"mean": rtf_mean, "std": rtf_std}
        print(f"RTF mean: {self.results['rtf']['mean']:.4f}")

        self.save_results()
        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Finished.")

    def set_hparams(self):
        self.hparams = self.hparams.from_dict(self.params)
        if len(self.hparams) == 0 and "hparams" not in self.params:
            raise ValueError(
                "\nNeither specific params or an hparam grid was specified in the config file."
                )

    def split_data(self):
        test_dirs = self.params.get("test_dirs")
        if test_dirs is not None:
            self.X_train, self.y_train, \
            self.X_val, self.y_val, \
            self.X_test, self.y_test = get_train_val_test_by_group(
                X=self.X,
                y=self.y,
                groups=self.groups,
                test_groups=test_dirs,
                val=self.params["val_split"],
                seed=self.seed
            )
        else:
            self.X_train, self.y_train, \
            self.X_val, self.y_val, \
            self.X_test, self.y_test = get_train_val_test(
                X=self.X,
                y=self.y,
                train=self.params["train_split"],
                val=self.params["val_split"],
                test=self.params["test_split"],
                seed=self.seed
            )       

    def update_parameters(self, params):
        self.params.update(params)

    def update_hparams(self, hparams):
        hparams_dict = self.hparams.to_dict()
        hparams_dict.update(hparams)
        self.hparams = self.hparams.from_dict(hparams_dict)

    def tune_hparams(self, hparams_dict):
        hparam_grid = build_hparam_grid(hparams_dict)
        hparam_grid = remove_redundant_configs(self, hparam_grid)

        print(f"Building and fitting models for {len(hparam_grid)} configurations...")
        best_score = 0
        best_hparams = None
        best_model = None
        for i, config in enumerate(hparam_grid):
            self.hparams = self.hparams.from_dict(config)
            self.build_model()
            self.fit_model(verbose=False)
            score = self.evaluate_split("val", verbose=False)["f1-score"]
            print(f"\tConfig {i + 1}/{len(hparam_grid)}: {config} scored {score * 100:.2f} % f1-score in val")

            if score > best_score:
                best_score = score
                best_hparams = self.hparams
                new_best_model = self.model

                if best_model is not None:
                    self.model = best_model
                    best_model = None
                    self.free_memory()

                best_model = new_best_model
            else:
                self.free_memory()

        self.hparams = best_hparams
        self.model = best_model

        print(
            f"\t====> Keeping best model with hparams {best_hparams} "
            f"scoring val f1-score {best_score * 100:.2f} %."
        )

    def evaluate_split(self, split, verbose=True):
        if split == "train":
            X, y = self.X_train, self.y_train
        elif split == "val":
            X, y = self.X_val, self.y_val
        elif split == "test":
            X, y = self.X_test, self.y_test
        else:
            raise ValueError(f"Unknown split: '{split}'. Expected 'train', 'val', or 'test'.")

        y_pred = self.model.predict(X)
        return evaluate(y_pred, y, verbose)
    
    def evaluate_all(self):
        print("========== TRAIN EVAL ==========")
        self.results["train"] = self.evaluate_split("train")
        print("\n========== VAL EVAL ==========")
        self.results["val"] = self.evaluate_split("val")
        print("\n========== TEST EVAL ==========")
        self.results["test"] = self.evaluate_split("test")

    def preprocess_data(self):
        pass

    def normalize_data(self, verbose=True):
        pass

    def prepare_data_dims(self):
        pass

    def free_memory(self):
        pass

    @abstractmethod
    def set_parameters(self):
        pass

    @abstractmethod
    def load_data(self):
        pass

    @abstractmethod
    def build_model(self):
        pass

    @abstractmethod
    def fit_model(self, verbose=True):
        pass

    @abstractmethod
    def save_results(self):
        pass

    @abstractmethod
    def inference_pipeline(self, path):
        pass


# SVM
class SVMExperiment(ClassificationExperiment):
    feats_path: str
    prr_params_path: str

    def __init__(self):
        super().__init__()
        self.hparams = SVMHparams()

    def set_parameters(self):
        load_dotenv()
        self.data_path = os.environ.get("DATA_PATH")
        self.feats_path = os.environ.get("PRR_FEATS_PATH")
        self.prr_params_path = os.environ.get("PRR_ESTIMATION_HPARAMS_PATH")
        params_path = os.environ.get("SVM_EXP_PARAMS_PATH")
        self.params = load_params(params_path)
        
        self.seed = self.params["seed"]
        np.random.seed(self.seed)

        self.save_path = Path(self.params["save_path"])
        self.results_path = self.save_path / "results.yaml"
        self.model_save_path = self.save_path / "model.pkl"
        self.params_save_path = self.save_path / "params.yaml"

    def load_data(self):
        X_knock, X_noise, knock_groups, noise_groups = load_knocks_noise_prr_feats(self.feats_path)
        self.X = np.concatenate([X_knock, X_noise])
        self.y = np.concatenate([np.ones(len(X_knock)), np.zeros(len(X_noise))])
        self.groups = np.concatenate([knock_groups, noise_groups])

    def normalize_data(self, verbose=True):
        self.mean, self.std = compute_feats_mean_std(self.X_train)
        self.X_train = normalize(self.X_train, self.mean, self.std)
        self.X_val = normalize(self.X_val, self.mean, self.std)
        self.X_test = normalize(self.X_test, self.mean, self.std)

        self.results["mean"] = self.mean.tolist()
        self.results["std"] = self.std.tolist()

        if verbose:
            print(f"\tMean: {np.array2string(self.mean, precision=2)}")
            print(f"\tStd: {np.array2string(self.std, precision=2)}")

    def build_model(self):
        self.model = SVM(self.hparams)

    def fit_model(self, verbose=True):
        self.model.fit(self.X_train, self.y_train)

    def save_results(self):
        os.makedirs(self.save_path, exist_ok=True)
        with open(self.results_path, "w") as f:
            yaml.dump(self.results, f, sort_keys=False)
        with open(self.params_save_path, "w") as f:
            yaml.dump(self.params, f, sort_keys=False)
        with open(self.model_save_path, "wb") as f:
            pickle.dump(self.model.clf, f)

    def inference_pipeline(self, path):
        prr_params = load_params(self.prr_params_path)
        soundfiles, sr = load_soundfiles([path])
        signal = remove_dc_offset(soundfiles[0])
        feats = compute_signal_prr_feats(signal, sr, **prr_params)[0]
        norm_feats = normalize(feats, self.mean, self.std)
        return self.model.predict(norm_feats.reshape(1, -1))


# TRAINABLE EXPERIMENT (DNN base)
class TrainableExperiment(ClassificationExperiment):
    sr: int
    architecture_path: Path
    curves_path: Path
    train_losses: list
    val_losses: list

    def __init__(self):
        super().__init__()
        self.hparams = DNNHparams()

    def load_data(self):
        X_knock, X_noise, self.sr, knock_groups, noise_groups = load_knocks_noise(self.data_path)
        self.X = np.concatenate([X_knock, X_noise])
        self.y = np.concatenate([np.ones(len(X_knock)), np.zeros(len(X_noise))])
        self.groups = np.concatenate([knock_groups, noise_groups])

    def fit_model(self, verbose=True):
        if verbose:
            log(f"Architecture:\n{self.model}", self.architecture_path, mode="w")
            log(f"\n# Parameters: {self.model.get_nn_nparams()}\n", self.architecture_path)
        self.train_losses, _, self.val_losses, _ = self.model.fit(
            self.X_train, self.y_train, self.X_val, self.y_val, verbose
        )

    def save_results(self):
        yaml.SafeDumper.add_representer(float, float_representer)

        fig = draw_losses(self.train_losses, self.val_losses)
        fig.savefig(self.curves_path, bbox_inches="tight")

        with open(self.results_path, "w") as f:
            yaml.safe_dump(self.results, f, sort_keys=False)

        with open(self.params_save_path, "w") as f:
            yaml.safe_dump(self.params, f, sort_keys=False)

        torch.save(self.model.network.state_dict(), self.model_save_path)

    def free_memory(self, collect=True):
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def setup_save_paths(self):
        self.save_path = Path(self.params["save_path"])
        os.makedirs(self.save_path, exist_ok=True)
        self.results_path = self.save_path / "results.yaml"
        self.architecture_path = self.save_path / "architecture.txt"
        self.curves_path = self.save_path / "losses.png"
        self.model_save_path = self.save_path / "model.pth"
        self.params_save_path = self.save_path / "params.yaml"


# FCNN
class FCNNExperiment(TrainableExperiment):
    def set_parameters(self):
        load_dotenv()
        self.data_path = os.environ.get("DATA_PATH")
        params_path = os.environ.get("FCNN_EXP_PARAMS_PATH")
        self.params = load_params(params_path)

        self.seed = self.params["seed"]
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        self.setup_save_paths()

    def preprocess_data(self):
        self.X = remove_dc_offset(self.X)

    def build_model(self):
        self.model = TrainableBinaryClassifier(FCNN, self.hparams)

    def inference_pipeline(self, path):
        soundfiles, sr = load_soundfiles([path])
        signal = remove_dc_offset(soundfiles[0])
        return self.model.predict(signal.reshape(1, -1))


# CNN
class CNNExperiment(TrainableExperiment):
    n_fft: int
    win_length: int
    hop_length: int

    def set_parameters(self):
        load_dotenv()
        self.data_path = os.environ.get("DATA_PATH")
        params_path = os.environ.get("CNN_EXP_PARAMS_PATH")
        self.params = load_params(params_path)

        self.seed = self.params["seed"]
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        self.n_fft = self.params["n_fft"]
        self.win_length = self.params["win_length"]
        self.hop_length = self.params["hop_length"]
        self.setup_save_paths()

    def preprocess_data(self):
        self.X = remove_dc_offset(self.X)
        self.X = compute_spectrograms(self.X, self.n_fft, self.win_length, self.hop_length)

    def normalize_data(self, verbose=True):
        self.mean, self.std = compute_specs_mean_std(self.X_train)
        self.X_train = normalize(self.X_train, self.mean, self.std)
        self.X_val = normalize(self.X_val, self.mean, self.std)
        self.X_test = normalize(self.X_test, self.mean, self.std)

        self.results["mean"] = self.mean.squeeze().tolist()
        self.results["std"] = self.std.squeeze().tolist()

        if verbose:
            print(f"\tFreq bins Mean: {np.array2string(self.mean.squeeze()[:10], precision=2)} ...")
            print(f"\tFreq bins Std: {np.array2string(self.std.squeeze()[:10], precision=2)} ...")

    def prepare_data_dims(self):
        self.X_train = np.expand_dims(self.X_train, axis=1)
        self.X_val = np.expand_dims(self.X_val, axis=1)
        self.X_test = np.expand_dims(self.X_test, axis=1)

    def build_model(self):
        self.model = TrainableBinaryClassifier(CNN, self.hparams)

    def inference_pipeline(self, path):
        soundfiles, sr = load_soundfiles([path])
        signal = remove_dc_offset(soundfiles[0])
        spec = compute_spectrograms(signal.reshape(1, -1), self.n_fft, self.win_length, self.hop_length)
        norm_spec = normalize(spec, self.mean, self.std)
        return self.model.predict(np.expand_dims(norm_spec, axis=1))