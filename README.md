# ECG Classification with a CNN + Bi-LSTM (PTB-XL)

Project for the Artificial Neural Networks and Deep Learning course. A hybrid 1D CNN + Bidirectional LSTM classifies 10-second, 12-lead ECGs into five diagnostic superclasses. One ECG can have more than one label.

> Course project only. This is not a medical device and must not be used for diagnosis.

## Contributors

| Name | Registration ID |
|---|---|
| Muhammad Samir | F24607013 |
| Muhammad Abdullah Khan | F24607018 |
| Muhammad Talha | F24607047 |
| Muhammad Wasi | F24607048 |
| Tahir Hussain | F24607045 |

## Links

- **Notebook (Kaggle):** https://www.kaggle.com/code/muhammadsamir013/ann-dl-pbl-f24607013
- **Dataset (PTB-XL on Kaggle):** https://www.kaggle.com/datasets/khyeh0719/ptb-xl-dataset

The dataset is not stored in this repository because of its size.

## Classes

| Label | Meaning |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial infarction |
| STTC | ST/T change |
| CD | Conduction disturbance |
| HYP | Hypertrophy |

## Method

1. **Data:** 21,837 ECGs at 100 Hz. The 1,424 with no superclass are dropped, leaving 20,413.
2. **Split by patient:** 16,318 train, 2,048 validation and 2,047 test ECGs, with no patient in more than one split. This is a custom split, not the official PTB-XL folds.
3. **Preprocessing:** 0.5-40 Hz bandpass filter, then per-lead z-score using training statistics only.
4. **Model:** three Conv1D blocks (32, 64, 128 filters), a Bi-LSTM (64 units), a dense layer (64 units) and five sigmoid outputs. About 146K parameters.
5. **Training:** weighted binary cross-entropy, Adam, early stopping. Decision thresholds are tuned on the validation set.

Age and sex inputs are supported in the code but were turned off for this run.

## Test results

| Class | AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| NORM | 0.968 | 0.881 | 0.900 | 0.890 |
| MI | 0.947 | 0.766 | 0.750 | 0.758 |
| STTC | 0.946 | 0.728 | 0.857 | 0.787 |
| CD | 0.914 | 0.720 | 0.780 | 0.749 |
| HYP | 0.925 | 0.569 | 0.718 | 0.635 |
| **Macro** | **0.940** | **0.733** | **0.801** | **0.764** |

The 95% confidence interval for macro AUC is 0.933 to 0.946 (patient-level bootstrap).

## Repository structure

```
├── app.py              Gradio app for testing the trained model
├── notebooks/          Original Kaggle notebook
├── ptbxl_outputs/      Trained model, normalization stats, classes, thresholds
├── src/
│   ├── config.py       Settings
│   ├── data.py         Loading, labels and patient split
│   ├── preprocessing.py  Filtering, normalization, class weights
│   ├── model.py        CNN + Bi-LSTM and loss
│   ├── train.py        Training entry point
│   └── evaluate.py     Thresholds, metrics and plots
├── requirements.txt
├── CHANGELOG.md
└── README.md
```

## Setup

```bash
git clone <repository-url>
cd <repository-folder>
pip install -r requirements.txt
```

## Train the model

1. Download the dataset from the link above and extract it.
2. Set `data_folder` in `src/config.py` to the extracted folder.
3. Run from the repository folder:

   ```bash
   python -m src.train
   ```

A GPU is recommended. The random seed is 42, but GPU results can differ slightly between runs.

## Run the app

```bash
python app.py
```

Then open http://127.0.0.1:7860. The app accepts a `.npy` file of shape (1000, 12), a `.csv` file with 12 columns, or a WFDB `.dat` + `.hea` pair.
