import numpy as np
from sklearn.model_selection import train_test_split
import torch


def aggregate(array, method="median"):
    if not isinstance(array, list):
        return array
    match method:
        case "":
            return array[0]
        case "mean":
            return np.mean(array)
        case "median":
            return np.median(array)
        case _:
            raise ValueError(f"{method} is not a valid method to aggregate")


def get_train_val_test(X, y, train, val, test, seed):
    val_test_split = val + test
    test_split = test / val_test_split

    X_train, X_val_test, y_train, y_val_test = train_test_split(
        X, y, 
        test_size=val_test_split, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_val_test, y_val_test, 
        test_size=test_split, stratify=y_val_test, random_state=seed
    )

    return X_train, y_train, X_val, y_val, X_test, y_test


def get_train_val_test_by_group(X, y, groups, test_groups, val, seed):
    test_mask = np.isin(groups, test_groups)
    X_test, y_test = X[test_mask], y[test_mask]

    X_trainval, y_trainval = X[~test_mask], y[~test_mask]
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val,
        stratify=y_trainval,
        random_state=seed
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def summarize_split(name, y):
    n = len(y)
    n_knock = sum(y)
    n_noise = n - n_knock

    print(f"{name}:")
    print(f"  Total samples: {n:d}")
    print(f"  Knock (1): {int(n_knock)} ({n_knock / n:.2%})")
    print(f"  Noise (0): {int(n_noise)} ({n_noise / n:.2%})\n")


def log(message, filepath, mode="a"):
    print(message)
    with open(filepath, mode) as f:
        f.write(message + "\n")


def float_representer(dumper, value):
    text = format(value, "f").rstrip("0").rstrip(".")
    if "." not in text:
        text += ".0"
    return dumper.represent_scalar(
        "tag:yaml.org,2002:float",
        text
    )


def tensor_to_numpy(x: torch.Tensor, squeeze: bool=True) -> np.ndarray:
    if squeeze:
        x = x.squeeze()
    return x.detach().cpu().numpy()


def numpy_to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.Tensor(x)