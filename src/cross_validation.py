from collections import Counter
import ctypes
from datetime import datetime
import itertools
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split
import yaml

from src.evaluation import evaluate


class NestedCV:
    def __init__(
        self, 
        class_exp, 
        flat_hparams, 
        n_outer, 
        n_inner,
        val_size, 
        random_state,
        save_path
    ):
        self.class_exp = class_exp
        self.n_outer = n_outer
        self.n_inner = n_inner
        self.val_size = val_size
        self.random_state = random_state
        self.save_path = Path(save_path)
        self.outer_scores = []
        self.outer_precisions = []
        self.outer_recalls = []
        self.selected_config = []

        hparam_grid = build_hparam_grid(flat_hparams)
        self.hparam_grid = remove_redundant_configs(class_exp(), hparam_grid)
        print(f"Using {len(self.hparam_grid)} useful configs out of {len(hparam_grid)} initial configs:")
        for i, config in enumerate(self.hparam_grid):
            print(f"Config {i + 1}/{len(self.hparam_grid)}: {config}")
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

    def run(self):
        exp = self.class_exp()
        exp.set_parameters()

        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Loading data...")
        exp.load_data()
        print(f"Loaded {int(exp.y.sum())} knocks and {int(-np.sum(exp.y - 1))} noise events.")

        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Preprocessing data...")
        exp.preprocess_data()
        X = exp.X
        y = exp.y

        results = {
            "meta": {
                "n_outer": self.n_outer,
                "n_inner": self.n_inner,
                "val_size": self.val_size,
                "random_state": self.random_state,
                "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            },
            "outer_folds": []
        }

        outer_skf = StratifiedKFold(
            n_splits=self.n_outer, 
            shuffle=True, 
            random_state=self.random_state
        )
        outer_folds = outer_skf.split(X, y)
        for fold_idx, (train_val_idx, test_idx) in enumerate(outer_folds):
            print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] OUTER FOLD {fold_idx + 1}/{self.n_outer}...")
            log_mem(f"Fold {fold_idx + 1} start mem")

            best_config, best_inner_scores, inner_results = self.inner_search(
                X, y, train_val_idx
            )
            print(f"\nBest inner config: {best_config} (F1-Score: {best_inner_scores['f1-score']:.4f})")
            self.selected_config.append(best_config)

            train_idx, val_idx = train_test_split(
                train_val_idx, 
                test_size=self.val_size, 
                stratify=y[train_val_idx],
                shuffle=True,
                random_state=self.random_state
            )
            outer_scores = self.train_and_eval(
                X[train_idx], y[train_idx],
                X[val_idx], y[val_idx],
                X[test_idx], y[test_idx],
                best_config
            )
            print(f"Outer fold {fold_idx + 1} test score: {outer_scores['test']['f1-score']:.4f}")
            self.outer_scores.append(outer_scores["test"]["f1-score"])
            self.outer_precisions.append(outer_scores["test"]["precision"])
            self.outer_recalls.append(outer_scores["test"]["recall"])

            outer_fold_results = {
                "fold": fold_idx + 1,
                "best_config": best_config,
                "best_inner_f1": round(float(best_inner_scores["f1-score"]), 4),
                "best_inner_precision": round(float(best_inner_scores["precision"]), 4),
                "best_inner_recall": round(float(best_inner_scores["recall"]), 4),
                "train_f1": round(float(outer_scores["train"]["f1-score"]), 4),
                "train_precision": round(float(outer_scores["train"]["precision"]), 4),
                "train_recall": round(float(outer_scores["train"]["recall"]), 4),
                "val_f1": round(float(outer_scores["val"]["f1-score"]), 4),
                "val_precision": round(float(outer_scores["val"]["precision"]), 4),
                "val_recall": round(float(outer_scores["val"]["recall"]), 4),
                "test_f1": round(float(outer_scores["test"]["f1-score"]), 4),
                "test_precision": round(float(outer_scores["test"]["precision"]), 4),
                "test_recall": round(float(outer_scores["test"]["recall"]), 4),
                "inner_search": inner_results,
            }
            results["outer_folds"].append(outer_fold_results)

            outer_fold_path = self.save_path.with_stem(f"{self.save_path.stem}_{fold_idx + 1}")
            with open(outer_fold_path, "w") as f:
                yaml.dump(results, f, default_flow_style=False, sort_keys=False)

            log_mem(f"Fold {fold_idx + 1} end mem")

        results["summary"] = self.report()
        with open(self.save_path, "w") as f:
            yaml.dump(results, f, default_flow_style=False, sort_keys=False)
        print(f"\n[{datetime.now():%d/%m/%Y %H:%M:%S}] Results saved to {self.save_path}")

    def inner_search(self, X, y, indices):
        inner_skf = StratifiedKFold(
            n_splits=self.n_inner, 
            shuffle=True, 
            random_state=self.random_state
        )

        inner_fold_idx = list(inner_skf.split(indices, y[indices])) # Generator to list
        config_f1_scores = []
        results = []

        for i, config in enumerate(self.hparam_grid):
            fold_f1_scores = []
            fold_precisions = []
            fold_recalls = []
            config_fold_log = []
            
            for fold_idx, (inner_train_val_idx, inner_test_idx) in enumerate(inner_fold_idx):
                train_val_idx = indices[inner_train_val_idx]
                test_idx = indices[inner_test_idx]

                y_train_full = y[train_val_idx]
                train_idx, val_idx = train_test_split(
                    train_val_idx, 
                    test_size=self.val_size, 
                    stratify=y_train_full,
                    shuffle=True,
                    random_state=self.random_state
                )

                scores = self.train_and_eval(
                    X[train_idx], y[train_idx],
                    X[val_idx], y[val_idx],
                    X[test_idx], y[test_idx],
                    config
                )

                fold_f1_scores.append(scores["test"]["f1-score"])
                fold_precisions.append(scores["test"]["precision"])
                fold_recalls.append(scores["test"]["recall"])
                config_fold_log.append({
                    "fold": fold_idx + 1,
                    "train_f1": round(float(scores["train"]["f1-score"]), 4),
                    "train_precision": round(float(scores["train"]["precision"]), 4),
                    "train_recall": round(float(scores["train"]["recall"]), 4),
                    "val_f1": round(float(scores["val"]["f1-score"]), 4),
                    "val_precision": round(float(scores["val"]["precision"]), 4),
                    "val_recall": round(float(scores["val"]["recall"]), 4),
                    "test_f1": round(float(scores["test"]["f1-score"]), 4),
                    "test_precision": round(float(scores["test"]["precision"]), 4),
                    "test_recall": round(float(scores["test"]["recall"]), 4),
                })
                print(
                    f"\tInner fold {fold_idx + 1}/{self.n_inner}"
                    f" with config {i + 1}/{len(self.hparam_grid)}"
                    f" - F1-Score: {scores['test']['f1-score']:.4f}"
                )

            config_f1_mean = float(np.mean(fold_f1_scores))
            config_f1_std = float(np.std(fold_f1_scores))
            config_precision_mean = float(np.mean(fold_precisions))
            config_precision_std = float(np.std(fold_precisions))
            config_recall_mean = float(np.mean(fold_recalls))
            config_recall_std = float(np.std(fold_recalls))
            config_f1_scores.append(config_f1_mean)
            results.append({
                "config_idx": i + 1,
                "params": config,
                "mean_test_f1": round(config_f1_mean, 4),
                "std_test_f1": round(config_f1_std, 4),
                "mean_test_precision": round(config_precision_mean, 4),
                "std_test_precision": round(config_precision_std, 4),
                "mean_test_recall": round(config_recall_mean, 4),
                "std_test_recall": round(config_recall_std, 4),
                "folds": config_fold_log,
            })

        best_idx = int(np.argmax(config_f1_scores))
        best_scores = {
            "f1-score": config_f1_scores[best_idx],
            "precision": results[best_idx]["mean_test_precision"],
            "recall": results[best_idx]["mean_test_recall"],
        }
        return self.hparam_grid[best_idx], best_scores, results

    def train_and_eval(self, X_train, y_train, X_val, y_val, X_test, y_test, hparams):
        exp = self.class_exp() # Creates fresh experiment with hparams attribute
        exp.update_hparams(hparams) # Updates with new config

        # Sets data instead of loading
        exp.X_train, exp.y_train = X_train, y_train
        exp.X_val, exp.y_val = X_val, y_val
        exp.X_test, exp.y_test = X_test, y_test

        # Continues with normal pipeline
        exp.normalize_data(verbose=False)
        exp.prepare_data_dims()
        exp.build_model()
        exp.fit_model(verbose=False)

        y_pred_train = exp.model.predict(exp.X_train)
        y_pred_val = exp.model.predict(exp.X_val)
        y_pred_test = exp.model.predict(exp.X_test)

        scores = {
            "train": evaluate(y_pred_train, y_train, verbose=False),
            "val": evaluate(y_pred_val, y_val, verbose=False),
            "test": evaluate(y_pred_test, y_test, verbose=False),
        }

        exp.free_memory()
        del exp # no gc needed, no more references to exp in the method
        ctypes.CDLL("libc.so.6").malloc_trim(0) # release trimmable heap memory
        return scores

    def report(self):
        mean_score = float(np.mean(self.outer_scores))
        std_score = float(np.std(self.outer_scores))
        mean_precision = float(np.mean(self.outer_precisions))
        std_precision = float(np.std(self.outer_precisions))
        mean_recall = float(np.mean(self.outer_recalls))
        std_recall = float(np.std(self.outer_recalls))

        print(f"\nNESTED CV RESULTS")
        print(f"Outer scores: {[f'{s:.4f}' for s in self.outer_scores]}")
        print(f"Mean F1-Score: {mean_score:.4f} ± {std_score:.4f}")
        print(f"Mean Precision: {mean_precision:.4f} ± {std_precision:.4f}")
        print(f"Mean Recall: {mean_recall:.4f} ± {std_recall:.4f}")
        print(f"Selected params per fold:")
        for i, p in enumerate(self.selected_config):
            print(f"  Fold {i+1}: {p}")

        # Most frequently selected config
        counts = Counter([str(p) for p in self.selected_config])
        most_common_str = counts.most_common(1)[0][0]
        print(f"\nMost frequently selected config: {most_common_str}")

        # Per-outer-fold mean/std (each fold has only one test score here, so
        # mean == score and std == 0; kept for structural consistency with inner)
        per_fold_summary = [
            {
                "fold": i + 1,
                "test_f1": round(float(s), 4),
                "test_precision": round(float(self.outer_precisions[i]), 4),
                "test_recall": round(float(self.outer_recalls[i]), 4),
                "best_config": self.selected_config[i],
            }
            for i, s in enumerate(self.outer_scores)
        ]

        return {
            "outer_fold_results": per_fold_summary,
            "mean_test_f1": round(mean_score, 4),
            "std_test_f1": round(std_score, 4),
            "mean_test_precision": round(mean_precision, 4),
            "std_test_precision": round(std_precision, 4),
            "mean_test_recall": round(mean_recall, 4),
            "std_test_recall": round(std_recall, 4),
            "most_frequent_config": most_common_str,
        }


def remove_redundant_configs(class_exp, hparam_grid):
    seen = set()
    new_hparam_grid = []
    for config in hparam_grid:
        correct_hparams_dict = class_exp.hparams.from_dict(config).mask().to_dict()
        cleaned = {k: v for k, v in correct_hparams_dict.items() if v is not None}
        key = tuple(sorted(cleaned.items()))
        if key not in seen:
            seen.add(key)
            new_hparam_grid.append(config)
    return new_hparam_grid


def build_hparam_grid(flat_hparams):
    keys = list(flat_hparams.keys())
    values = [flat_hparams[key] for key in keys]
    return [
        dict(zip(keys, combination))
        for combination in itertools.product(*values)
    ]


def log_mem(tag):
    import psutil, torch
    msg = f"[{tag}] RSS={psutil.Process().memory_info().rss/1e9:.2f}GB"
    if torch.cuda.is_available():
        msg += f" | alloc={torch.cuda.memory_allocated()/1e9:.2f}GB reserved={torch.cuda.memory_reserved()/1e9:.2f}GB"
    print(msg)