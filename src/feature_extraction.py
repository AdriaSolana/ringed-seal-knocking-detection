import librosa as lb
import numpy as np
import os
import pandas as pd

from src.data_loading import get_wav_paths
from src.prr_estimation import *
from src.utils import aggregate


def compute_prr_df(signals, sr, params):
    feats = []
    for signal in signals:
        signal_feats, feat_names = compute_signal_prr_feats(signal, sr, **params)
        feats.append(signal_feats)

    return pd.DataFrame(np.array(feats), columns=feat_names)


def compute_prr_feats(signals, sr, params):
    feats = [
        compute_signal_prr_feats(signal, sr, **params)[0] 
        for signal in signals
    ]
    return np.array(feats)
    

def compute_signal_prr_feats(
    signal, sr,
    low_prr, high_prr,
    harm_th,
    n_fft, win_length, hop_length
):
    stats = [   
                "Power (dB)", "ZCR",
                "AUTOCORR PRR (Hz)", "AUTOCORR Rel. Amp.", 
                "AMDF PRR (Hz)", "AMDF Rel. Amp.", 
                "YIN PRR (Hz)", "YIN harmonic rate", "YIN argmin",
                "PCEN ENV AUTOCORR PRR (Hz)", "PCEN ENV AUTOCORR Rel. Amp.",
                "PCEN MODSPEC PRR (Hz)", "PCEN MODSPEC Rel. Amp.",
            ]

    # Initialize stats dict
    feat_dict = dict(zip(stats, [np.nan]*len(stats)))

    # Basic features
    feat_dict["Power (dB)"] = 10 * np.log10(np.mean(np.abs(signal) ** 2))
    feat_dict["ZCR"] = lb.feature.zero_crossing_rate(
        signal, 
        frame_length=len(signal), 
        hop_length=len(signal), 
        center=False
    ).item()

    frames = [signal] # Estimators are windowed by default, except yin

    #   Autcorrelation
    pitches, rel_amps = autocorr(frames, sr, low_prr, high_prr)
    feat_dict["AUTOCORR PRR (Hz)"] = aggregate(pitches)
    feat_dict["AUTOCORR Rel. Amp."] = aggregate(rel_amps)
    
    #   AMDF
    pitches, rel_amps = AMDF(frames, sr, low_prr, high_prr)
    feat_dict["AMDF PRR (Hz)"] = aggregate(pitches)
    feat_dict["AMDF Rel. Amp."] = aggregate(rel_amps)

    #   Yin
    pitches, harmonic_rates, argmins = compute_yin(
        signal, sr, 
        f0_min=low_prr, f0_max=high_prr, 
        harmo_thresh=harm_th
    )
    feat_dict["YIN PRR (Hz)"] = aggregate(pitches)
    feat_dict["YIN harmonic rate"] = aggregate(harmonic_rates)
    feat_dict["YIN argmin"] = aggregate(argmins)

    #   PCEN Autocorrelation and Modulation Spectrogram
    prr_autocorr, prr_modspec, rel_amp_autocorr, rel_amp_modspec = estimate_prr_pcen(
        frames, sr, 
        prr_min=low_prr, prr_max=high_prr, 
        n_fft=n_fft, win_length=win_length, hop_length=hop_length
    )
    feat_dict["PCEN ENV AUTOCORR PRR (Hz)"] = aggregate(prr_autocorr) 
    feat_dict["PCEN ENV AUTOCORR Rel. Amp."] = aggregate(rel_amp_autocorr)
    feat_dict["PCEN MODSPEC PRR (Hz)"] = aggregate(prr_modspec)
    feat_dict["PCEN MODSPEC Rel. Amp."] = aggregate(rel_amp_modspec)

    return list(feat_dict.values()), list(feat_dict.keys())


def compute_spectrograms(signals, n_fft, win_length, hop_length):
    specs = None
    for i, signal in enumerate(signals):
        spec = lb.amplitude_to_db(
                    np.abs(
                        lb.stft(
                            signal, n_fft=n_fft, win_length=win_length, hop_length=hop_length
                        )
                    ), ref=1
                )
        if i == 0:
            specs = np.empty((len(signals), *spec.shape), dtype=np.float32)
        specs[i] = spec
    return specs