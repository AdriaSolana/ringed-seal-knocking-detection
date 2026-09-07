import csv
from datetime import datetime
from dotenv import load_dotenv
import os
from pathlib import Path
import soundfile as sf

from src.feature_extraction import compute_signal_prr_feats
from src.normalization import remove_dc_offset
from src.data_loading import get_wav_paths, load_params


def main():
    load_dotenv()
    data_path = os.environ.get("DATA_PATH")
    out_path = os.environ.get("PRR_FEATS_PATH")
    knock_out_path = Path(out_path) / "knock.csv"
    noise_out_path = Path(out_path) / "noise.csv"
    meta_out_path = Path(out_path) / "meta.csv"
    prr_params_path = os.environ.get("PRR_ESTIMATION_HPARAMS_PATH")

    params = load_params(prr_params_path)

    print(datetime.now())   
    knock_soundfiles, noise_soundfiles, _, _ = get_wav_paths(data_path)

    print("Processing knocking calls...")
    process_wavs(knock_soundfiles, knock_out_path, meta_out_path, params)

    print()
    print(datetime.now())
    print("Processing noise...")
    process_wavs(noise_soundfiles, noise_out_path, meta_out_path, params)

    print()
    print(datetime.now())
    return 


def process_wavs(soundfiles, out_path, meta_out_path, params):
    write_meta_header = not meta_out_path.exists() or meta_out_path.stat().st_size == 0

    with open(out_path, "w", newline="") as f, \
         open(meta_out_path, "a", newline="") as m:
        writer = csv.writer(f)
        meta_writer = csv.writer(m)

        if write_meta_header:
            _, meta_names = parse_metadata(soundfiles[0])
            meta_writer.writerow(meta_names)

        for i, soundfile in enumerate(soundfiles):
            print(f"\tProcessing soundfile {i + 1}/{len(soundfiles)}")
            signal, sr = sf.read(soundfile)
            signal = remove_dc_offset(signal)
            feats, feat_names = compute_signal_prr_feats(signal, sr, **params)
            meta, _ = parse_metadata(soundfile)
            if i == 0:
                writer.writerow(feat_names)

            meta_writer.writerow(meta)
            writer.writerow(feats)
    return


def parse_metadata(path):
    path = Path(path)
    return (
    [path.parent.parent.name, path.parent.name, path.stem],
    ["Hydrophone", "Annotation", "Begin File"],
)


if __name__ == "__main__":
    main()