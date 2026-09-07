import numpy as np
import torch
import librosa
from scipy.fft import rfft, rfftfreq
import soundfile as sf


# Autocorrelation
def autocorr(x, fs, low_pitch, high_pitch):
    pitches = []
    rel_amps = []

    for i, segment in enumerate(x):
        corr = np.correlate(segment, segment, "same")
        shift_corr = np.roll(corr, np.int32(len(corr)/2))
        shift_corr = shift_corr[:np.int32(len(corr)/2)]
        
        low_lim = np.int32(fs/high_pitch)
        high_lim = np.int32(fs/low_pitch)

        if len(shift_corr) > low_lim:
            lag = low_lim + np.argmax(shift_corr[low_lim : high_lim]) 
            if lag != low_lim and lag != high_lim:
                period = lag / fs
                pitches.append(1/period)
                rel_amps.append(shift_corr[lag]/shift_corr[0])
            else:
                pitches.append(0)
                rel_amps.append(0)

        else:
            pitches.append(0)
            rel_amps.append(0)
            
    return pitches, rel_amps


# AMDF
def AMDF(x, fs, low_pitch, high_pitch):
    pitches = []
    rel_amps = []

    for i, segment in enumerate(x):
        amdf = np.zeros_like(segment[:np.int32(len(segment)/2)])
        for lag in range(0, len(amdf) - 1):
            diff = np.abs(segment - np.roll(segment, lag))
            amdf[lag] = np.sum(diff) / len(segment)
            
        low_lim = np.int32(fs/high_pitch)
        high_lim = np.int32(fs/low_pitch)
        if len(amdf) < high_lim:
            high_lim = np.int32(len(amdf))

        if len(amdf) > low_lim:
            lag = low_lim + np.argmin(amdf[low_lim : high_lim]) 
            if lag != low_lim and lag != high_lim:
                period = lag / fs
                pitches.append(1/period)
                median_in_range = np.median(amdf[low_lim:high_lim])
                rel_amp = 1 - (amdf[lag]/median_in_range)
                rel_amps.append(rel_amp)
            else:
                pitches.append(0)
                rel_amps.append(0)
        else:
            pitches.append(0)
            rel_amps.append(0)

    return pitches, rel_amps


# YIN by Patrice Guyot & Previous work by Robin Larvor, Maxime Le Coz and Lionel Koenig.
def differenceFunction(x, tau_max):
    x = np.array(x, np.float64)
    w = x.size
    tau_max = min(tau_max, w)
    x_cumsum = np.concatenate((np.array([0.]), (x * x).cumsum()))
    size = w + tau_max
    p2 = (size // 32).bit_length()
    nice_numbers = (16, 18, 20, 24, 25, 27, 30, 32)
    size_pad = min(x * 2 ** p2 for x in nice_numbers if x * 2 ** p2 >= size)
    fc = np.fft.rfft(x, size_pad)
    conv = np.fft.irfft(fc * fc.conjugate())[:tau_max]
    return x_cumsum[w:w - tau_max:-1] + x_cumsum[w] - x_cumsum[:tau_max] - 2 * conv


def cumulativeMeanNormalizedDifferenceFunction(df, N):
    cmndf = df[1:] * range(1, N) / np.cumsum(df[1:]).astype(float) #scipy method
    return np.insert(cmndf, 0, 1)


def getPitch(cmdf, tau_min, tau_max, harmo_th=0.1):
    tau = tau_min
    while tau < tau_max:
        if cmdf[tau] < harmo_th:
            while tau + 1 < tau_max and cmdf[tau + 1] < cmdf[tau]:
                tau += 1
            return tau
        tau += 1
    return 0    # if unvoiced


def compute_yin_windowed(sig, sr, w_len=8192, w_step=4096, f0_min=3, f0_max=70, harmo_thresh=0.1):
    timeScale = range(0, len(sig) - w_len, w_step)  # time values for each analysis window
    times = [t / float(sr) for t in timeScale]
    frames = [sig[t:t + w_len] for t in timeScale]

    pitches = [0.0] * len(timeScale)
    harmonic_rates = [0.0] * len(timeScale)
    argmins = [0.0] * len(timeScale)

    for i, frame in enumerate(frames):
        pitches[i], harmonic_rates[i], argmins[i] = compute_yin(frame, sr, f0_min, f0_max, harmo_thresh)

    return pitches, harmonic_rates, argmins


def compute_yin(sig, sr, f0_min, f0_max, harmo_thresh):
    tau_min = int(sr / f0_max)
    tau_max = int(sr / f0_min)
    if tau_max >= len(sig):
        print("Warning: frame length", len(sig), "shorter than tau max", tau_max, "for f0 min", f0_min, "Hz. Clipping tau max.")
        tau_max = len(sig)

    #Compute YIN
    df = differenceFunction(sig, tau_max)
    cmdf = cumulativeMeanNormalizedDifferenceFunction(df, tau_max)
    p = getPitch(cmdf, tau_min, tau_max, harmo_thresh)

    #Get results
    tau_argmin = np.argmin(cmdf)
    argmin = float(sr / tau_argmin) if tau_argmin > tau_min else 0
    if p != 0: # A pitch was found
        pitch = float(sr / p)
        harmonic_rate = cmdf[p]
    else: # No pitch, but we compute a value of the harmonic rate
        pitch = 0
        harmonic_rate = min(cmdf)

    return pitch, harmonic_rate, argmin


# PCEN AUTOCORRELATION AND MODULATION SPECTROGRAMS
def estimate_prr_pcen(y, sr, prr_min, prr_max, n_fft, win_length, hop_length):
    prr_autocorrs = []
    prr_modspecs = []
    rel_amp_autocorrs = [] 
    rel_amp_modspecs = []

    for i, frame in enumerate(y):
        n_fft_frame = int(min(n_fft, 2 ** int(np.floor(np.log2(len(frame))))))
        win_length_frame = int(min(win_length, n_fft_frame))
        hop_length_frame = max(win_length_frame // 8, 1)
        S = np.abs(librosa.stft(frame, n_fft=n_fft_frame, win_length=win_length_frame, hop_length=hop_length_frame, window="hann"))
        P = librosa.pcen(S * (2 ** 31), sr=sr) # Scale values for pcen
        if P.shape[1] > 60:
            P = P[:, 30:] # Skip initial strong transient due to pcen
        else:
            transient_crop = min(int(p.shape[1] * 0.25), 1)
            P = P[:, transient_crop:]

        # Collapse frequency dimension
        envelope = np.sum(P, axis=0)
        envelope = envelope - np.mean(envelope)
        env_sr = sr / hop_length

        # AUTOCORRELATION PRR
        ac = np.correlate(envelope, envelope, mode="full")
        ac = ac[len(ac)//2:]
        min_lag = int(env_sr / prr_max)
        max_lag = int(env_sr / prr_min)
        search_region = ac[min_lag:max_lag]
        peak_idx = np.argmax(search_region)
        lag = peak_idx + min_lag

        prr_autocorr = env_sr / lag
        rel_amp_autocorr = ac[lag] / ac[0]

        # MODULATION SPECTRUM PRR
        mod_spec = np.abs(rfft(envelope))**2
        freqs = rfftfreq(len(envelope), d=1/env_sr)
        mask = ((freqs >= prr_min) & (freqs <= prr_max))

        prr_modspec = freqs[mask][np.argmax(mod_spec[mask])]

        band = mod_spec[mask]
        band = band + 1e-12
        p = band / np.sum(band)
        entropy = -np.sum(p * np.log(p))
        entropy /= np.log(len(p))
        rel_amp_modspec = 1.0 - entropy

        prr_autocorrs.append(prr_autocorr)
        prr_modspecs.append(prr_modspec)
        rel_amp_autocorrs.append(rel_amp_autocorr)
        rel_amp_modspecs.append(rel_amp_modspec)

    return prr_autocorrs, prr_modspecs, rel_amp_autocorrs, rel_amp_modspecs