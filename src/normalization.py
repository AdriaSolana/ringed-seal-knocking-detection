import numpy as np


def remove_dc_offset(x):
    return x - x.mean(axis=-1, keepdims=True)


def compute_feats_mean_std(feats):
    return feats.mean(axis=0), feats.std(axis=0)


def compute_specs_mean_std(specs):
    return (
        specs.mean(axis=(0, 2), keepdims=True),
        specs.std(axis=(0, 2), keepdims=True)
    )


def normalize(data, mean, std, eps=1e-8):
    return (data - mean) / (std + eps)
