# Automatic parameter estimation and detection of ringed seal knocking vocalizations

Code accompanying a study on the automatic detection of ringed seal (*Pusa hispida*) knocking vocalizations and the estimation of their **pulse repetition rate (PRR)** from underwater acoustic recordings.

The repository provides:

- Feature extraction for PRR estimation (autocorrelation, AMDF, YIN, and PCEN-based envelope/modulation-spectrum methods, with and without Teager-Kaiser pre-filtering).
- Three knock-vs-noise binary classifiers: an **SVM** trained on PRR features, a fully-connected network (**MLP**) trained on raw waveforms, and a **CNN** trained on spectrograms.
- A single-split training pipeline and a nested cross-validation pipeline for hyperparameter search and unbiased performance estimation.


## Requirements

- Python 3.10+
- `numpy`, `scipy`, `pandas`, `librosa`, `soundfile`, `scikit-learn`, `torch`, `pyyaml`, `python-dotenv`, `psutil`

Install with:

```bash
pip install -r requirements.txt
```

The repository includes an example dotenv file `.env.example` with paths to config files and output directories. 
The tested parameters for the cross-validation, classification, and PRR extraction experiments are saved in YAML config files within `./parameters`.


## Main utilities

**1. Extract the features derived from the PRR estimation audio events**:

```bash
python extract_PRR_feats.py
```

**2. Train and evaluate a single classifier:**

```bash
python classification_pipeline.py svm    # or: mlp | cnn
```

**3. Run nested cross-validation**:

```bash
python cv_pipeline.py svm    # or: mlp | cnn
```


## Citation

If you use this code, please cite the associated paper (citation details to be added upon publication).


## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
