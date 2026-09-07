import os
import numpy as np
from pathlib import Path
import soundfile as sf
import torch
from torch.utils.data import TensorDataset, DataLoader
import yaml


def get_wav_paths(data_path):
    data_path = Path(data_path)
    knock_paths = []
    noise_paths = []
    knock_groups = []
    noise_groups = []
    for hydrophone_dir in data_path.iterdir():
        if not hydrophone_dir.is_dir():
            continue
        knock_files = list((hydrophone_dir / "Knocking").glob("*.wav"))
        noise_files = list((hydrophone_dir / "Noise").glob("*.wav"))
        knock_paths.extend(str(path) for path in knock_files)
        noise_paths.extend(str(path) for path in noise_files)
        knock_groups.extend([hydrophone_dir.name] * len(knock_files))
        noise_groups.extend([hydrophone_dir.name] * len(noise_files))
    return (
        np.array(knock_paths, dtype=str), np.array(noise_paths, dtype=str),
        np.array(knock_groups, dtype=str), np.array(noise_groups, dtype=str),
    )

            
def load_soundfiles(paths):
    wavs, sr = None, None
    for i, path in enumerate(paths):
        wav, sr = sf.read(path)
        if i == 0:
            wavs = np.empty((len(paths), len(wav)), dtype=np.float32)
        wavs[i] = wav
    return wavs, sr


def load_knocks_noise(data_path):
    knock_paths, noise_paths, knock_groups, noise_groups = get_wav_paths(data_path)
    knocks, sr = load_soundfiles(knock_paths)
    noise, _ = load_soundfiles(noise_paths)
    return knocks, noise, sr, knock_groups, noise_groups


def load_knocks_noise_prr_feats(data_path):
    knocks_path = Path(data_path) / "knock.csv"
    noise_path = Path(data_path) / "noise.csv"
    meta_path = Path(data_path) / "meta.csv"

    knock_feats = np.loadtxt(knocks_path, delimiter=",", skiprows=1)
    noise_feats = np.loadtxt(noise_path, delimiter=",", skiprows=1)

    meta = np.loadtxt(meta_path, delimiter=",", skiprows=1, dtype=str)
    knock_groups = meta[meta[:, 1] == "Knocking", 0]
    noise_groups = meta[meta[:, 1] == "Noise", 0]

    return knock_feats, noise_feats, knock_groups, noise_groups


def load_params(path):
    with open(path, "r") as f:
        params = yaml.safe_load(f) 
    return params


# Avoid unnecessary copies if X is C-contiguous and float32 (librosa default)
def get_torch_dataset(X: np.ndarray, y: np.ndarray) -> TensorDataset:
    X_tensor = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)) 
    y_tensor = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    return TensorDataset(X_tensor, y_tensor)


def get_torch_dataloader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = get_torch_dataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)