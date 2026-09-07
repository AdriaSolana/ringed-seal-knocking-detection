import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import time

from src.data_loading import get_wav_paths
from src.models import Model


def evaluate(predictions, ground_truth, verbose=True):
    TP = sum([1 for i in range(len(predictions)) if predictions[i] == 1 and ground_truth[i] == 1])
    TN = sum([1 for i in range(len(predictions)) if predictions[i] == 0 and ground_truth[i] == 0])
    FP = sum([1 for i in range(len(predictions)) if predictions[i] == 1 and ground_truth[i] == 0])
    FN = sum([1 for i in range(len(predictions)) if predictions[i] == 0 and ground_truth[i] == 1])
    FNR = FN / sum([1 for i in range(len(ground_truth)) if ground_truth[i] == 1])
    FPR = FP / sum([1 for i in range(len(ground_truth)) if ground_truth[i] == 0])

    accuracy = (TP + TN) / len(predictions)
    precision = TP / (TP + FP) if (TP + FP) != 0 else 0
    recall = TP / (TP + FN) if (TP + FN) != 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
    confusion_matrix = [[TP, FP], [FN, TN]]

    if verbose:
        print(f"Accuracy: {accuracy:.4f}\n")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4}")
        print(f"F1-score: {f1_score:.4f}\n")
        print(f"False negatives ratio: {FNR:.4f}")
        print(f"False positives ratio: {FPR:.4f}\n")
        print("Confusion matrix ([[TP, FP], [FN, TN]]):")
        for row in confusion_matrix:
            print(row)

    results = {
        "TP": TP, "TN": TN, "FP": FP, "FN": FN, 
        "FPR": FPR, "FNR": FNR, "accuracy": accuracy,
        "precision": precision, "recall": recall, "f1-score": f1_score
    }
    return results


def draw_losses(train_losses, val_losses=None):
    fig, ax = plt.subplots()
    ax.set_title("Loss curves")
    ax.plot(train_losses, label="Train")
    if val_losses is not None:
        ax.plot(val_losses, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    return fig


def compute_rtf(data_path, pipeline, n=100):
    knocks_path, noise_path, _, _ = get_wav_paths(data_path)
    paths = np.concatenate([knocks_path, noise_path])
    indices = np.random.choice(len(paths), size=n, replace=False)

    info = sf.info(paths[indices[0]])
    sample_duration = info.duration
    sr = info.samplerate

    times = []
    for i in indices:
        start = time.time()
        pipeline(paths[i])
        times.append(time.time() - start)
    rtf_mean = np.mean(times) / sample_duration
    rtf_std = np.std(times) / sample_duration
    return float(rtf_mean), float(rtf_std)