# Seizure recognition from short EEG windows

Does adding relative band powers and Haar energies improve seizure F1 over five time-domain statistics? This offline course experiment compares three random forests and a constant negative control. It is not a clinical tool.

## Run

Use 64-bit Python 3.11 and a terminal in the folder containing run.py. On Windows PowerShell:

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe run.py
    .\.venv\Scripts\python.exe verify.py

On macOS or Linux:

    python3.11 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python run.py
    .venv/bin/python verify.py

## Data

The first run requests the public Kaggle archive. If the site asks for login or the connection fails, visit https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition and save the original unedited CSV as **data/Epileptic Seizure Recognition.csv** or save the archive as **data/eeg.zip**. The CSV takes priority. The code checks the SHA-256 of the decompressed CSV. A mismatch may indicate line-ending changes or a different release. Use the original bytes. Data are excluded from the repository.

## Method

The first column is used only to group rows. Remove X1. through X23. from the beginning of each identifier. All 500 suffixes occur 23 times each with one source label. These are inferred recording groups, not patient IDs. StratifiedKFold splits the sorted group table using all five source classes, shuffle enabled and seed 42. Each group contributes predictions in exactly one test fold. Class 1 is positive. Classes 2 to 5 are negative.

Each row contains 178 values. Detrend each row separately. Compare variance alone, five time features, and all 15 features including Hann periodogram fractions and four-level Haar energy fractions. The assumed rate is 173.61 Hz. Each forest uses 150 trees, minimum leaf size 2, balanced class weights and seed 42. No threshold optimization. Every run overwrites the results folder's four named outputs.

## Reference results

| Model | Accuracy | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|
| Always negative | 0.8000 | 0 | 0 | 1 | 0 |
| Variance | 0.9485 | 0.8272 | 0.9387 | 0.9510 | 0.8794 |
| Time | 0.9714 | 0.9125 | 0.9478 | 0.9773 | 0.9298 |
| Combined | 0.9790 | 0.9331 | 0.9639 | 0.9827 | 0.9482 |

- results/metrics.csv holds fold scores and pooled counts. Undefined precision is recorded as zero.
- results/predictions.csv follows CSV order, with group, fold, original class, binary label and four predictions.
- results/signals.png compares original and detrended windows.
- results/folds.png shows seizure F1 for the three forests.
- verify.py checks group isolation, counts, pooled and fold F1 and the reference total of 242 combined errors. It reads existing outputs and does not fit models. Run run.py before verifying a fresh experiment.

## Sources

Andrzejak et al. (2001), Physical Review E 64, 061907. https://doi.org/10.1103/PhysRevE.64.061907
Bonn EEG acquisition notes: https://neurophysicsbonn.de/downloads
CSV distribution: Harun Shimanto, Epileptic Seizure Recognition, Kaggle (linked above).
