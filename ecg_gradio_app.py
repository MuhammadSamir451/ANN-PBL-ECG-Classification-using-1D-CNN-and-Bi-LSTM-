"""
Gradio app to test the PTB-XL CNN + Bi-LSTM ECG model.

Input : one 12-lead ECG as numbers (not an image).
          - a .npy file, shape (1000, 12)
          - a .csv file, 12 columns, one row per time step
          - a WFDB pair: the .dat and .hea file together (select both)
Output: the filtered ECG plot, probability for each class, and the predicted classes.

Run locally:
    pip install gradio wfdb tensorflow scipy pandas matplotlib
    pip uninstall -y jax jaxlib      (only if you get the numpy/StringDType error)
    python ecg_gradio_app.py         (then open http://127.0.0.1:7860)

Put these 4 files from the Kaggle output next to this script (or change model_folder):
    best_model.keras, norm_stats.npz, classes.json, thresholds.json
"""

import json
import os
import shutil
import tempfile

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # hide the oneDNN notice
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    # hide TensorFlow info messages

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, resample
from tensorflow import keras

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# CONFIG (must match the settings used in training)
# --------------------------------------------------------------------------
CONFIG = {
    "model_folder": r"C:\Users\hp\Downloads\ANN & DL\ptbxl_outputs",   # folder holding the 4 saved files
    "model_file": "best_model.keras",
    "signal_length": 1000,               # 10 seconds at 100 Hz
    "num_leads": 12,
    "sampling_rate": 100,
    "filter_low_hz": 0.5,
    "filter_high_hz": 40.0,
    "filter_order": 3,
    "max_age": 90,
    "share_link": False,                 # False = only on this computer; True = public link
}

LEAD_NAMES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


# --------------------------------------------------------------------------
# Load the saved model and training files once, when the app starts
# --------------------------------------------------------------------------
def load_saved_files():
    """Load the model, normalization stats, class names, and thresholds."""
    folder = CONFIG["model_folder"]
    paths = {
        "model": os.path.join(folder, CONFIG["model_file"]),
        "stats": os.path.join(folder, "norm_stats.npz"),
        "classes": os.path.join(folder, "classes.json"),
        "thresholds": os.path.join(folder, "thresholds.json"),
    }
    for name, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError("Missing " + name + " file: " + path + " (check CONFIG['model_folder'])")

    model = keras.models.load_model(paths["model"], compile=False)
    stats = np.load(paths["stats"])
    with open(paths["classes"]) as class_file:
        class_names = json.load(class_file)
    with open(paths["thresholds"]) as threshold_file:
        thresholds = json.load(threshold_file)
    return model, stats, class_names, thresholds


model, norm_stats, class_names, class_thresholds = load_saved_files()
model_uses_demographics = len(model.inputs) == 2   # 2 inputs = signal + age/sex
print("Model loaded. Classes:", class_names, "| uses age/sex:", model_uses_demographics)


# --------------------------------------------------------------------------
# Reading the uploaded file
# --------------------------------------------------------------------------
def read_wfdb_pair(file_paths):
    """Read a WFDB record from an uploaded .dat + .hea pair; return signal and its sampling rate."""
    temp_folder = tempfile.mkdtemp()
    header_stem = None
    for path in file_paths:
        file_name = os.path.basename(path)
        shutil.copy(path, os.path.join(temp_folder, file_name))   # keep the original names so wfdb can match them
        if file_name.lower().endswith(".hea"):
            header_stem = os.path.splitext(file_name)[0]
    if header_stem is None:
        raise gr.Error("Please select the .hea file together with the .dat file.")
    signal, record_info = wfdb.rdsamp(os.path.join(temp_folder, header_stem))
    return signal, record_info["fs"]


def read_ecg_file(file_paths, user_sampling_rate):
    """Return (signal, sampling_rate) from the uploaded file(s)."""
    if not file_paths:
        raise gr.Error("Please upload an ECG file first.")

    lower_names = [path.lower() for path in file_paths]

    if any(name.endswith(".dat") or name.endswith(".hea") for name in lower_names):
        return read_wfdb_pair(file_paths)

    path = file_paths[0]
    if path.lower().endswith(".npy"):
        return np.load(path), user_sampling_rate

    if path.lower().endswith(".csv"):
        table = pd.read_csv(path, header=None).apply(pd.to_numeric, errors="coerce")
        table = table.dropna(how="all")          # drops a text header row if there is one
        return table.to_numpy(), user_sampling_rate

    raise gr.Error("Unsupported file type. Use .npy, .csv, or a .dat + .hea pair.")


# --------------------------------------------------------------------------
# Preprocessing (same steps as training)
# --------------------------------------------------------------------------
nyquist_hz = CONFIG["sampling_rate"] / 2
filter_numerator, filter_denominator = butter(
    CONFIG["filter_order"],
    [CONFIG["filter_low_hz"] / nyquist_hz, CONFIG["filter_high_hz"] / nyquist_hz],
    btype="band",
)


def make_shape_correct(signal, sampling_rate):
    """Turn any uploaded signal into exactly (1000, 12) at 100 Hz."""
    signal = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    if signal.ndim != 2:
        raise gr.Error("The ECG must be 2D (time x 12 leads). Got shape " + str(signal.shape))

    # Accept (12, time) as well and flip it
    if signal.shape[1] != CONFIG["num_leads"] and signal.shape[0] == CONFIG["num_leads"]:
        signal = signal.T
    if signal.shape[1] != CONFIG["num_leads"]:
        raise gr.Error("Expected 12 leads (columns). Got shape " + str(signal.shape))

    # Keep exactly 10 seconds (cut if longer, pad with zeros if shorter)
    samples_in_10_seconds = int(round(10 * sampling_rate))
    signal = signal[:samples_in_10_seconds]
    if len(signal) < samples_in_10_seconds:
        padding = np.zeros((samples_in_10_seconds - len(signal), CONFIG["num_leads"]))
        signal = np.vstack([signal, padding])

    # Bring to 100 Hz (1000 samples) if it was recorded at another rate
    if len(signal) != CONFIG["signal_length"]:
        signal = resample(signal, CONFIG["signal_length"], axis=0)
    return signal


def filter_signal(signal):
    """Bandpass 0.5-40 Hz on every lead (zero-phase, so the signal is not shifted)."""
    return filtfilt(filter_numerator, filter_denominator, signal, axis=0)


def normalize_signal(signal):
    """Z-score each lead using the TRAIN mean and std saved during training."""
    return ((signal - norm_stats["mean"]) / norm_stats["std"]).astype(np.float32)


# --------------------------------------------------------------------------
# Plot and prediction
# --------------------------------------------------------------------------
def plot_ecg(signal):
    """Draw all 12 leads in a 6x2 grid."""
    seconds = np.arange(signal.shape[0]) / CONFIG["sampling_rate"]
    figure, axes = plt.subplots(6, 2, figsize=(12, 9), sharex=True)
    for lead_index, axis in enumerate(axes.T.flatten()):
        axis.plot(seconds, signal[:, lead_index], linewidth=0.8)
        axis.set_ylabel(LEAD_NAMES[lead_index], rotation=0, labelpad=14)
    figure.suptitle("ECG after bandpass filter (0.5-40 Hz)")
    plt.tight_layout()
    return figure


def predict_ecg(uploaded_files, sampling_rate, age, sex):
    """Main function called by the app: file in -> plot, probabilities, summary out."""
    file_paths = uploaded_files if isinstance(uploaded_files, list) else [uploaded_files]
    file_paths = [path for path in file_paths if path]

    raw_signal, signal_rate = read_ecg_file(file_paths, sampling_rate)
    signal = make_shape_correct(raw_signal, signal_rate)
    filtered_signal = filter_signal(signal)
    model_input = {"signal": normalize_signal(filtered_signal)[np.newaxis]}

    # Only used when the saved model was trained with the age/sex branch
    if model_uses_demographics:
        age_value = min(float(age or norm_stats["median_age"]), CONFIG["max_age"]) / 100.0
        sex_value = 1.0 if sex == "Female" else 0.0
        model_input["demographics"] = np.array([[age_value, sex_value]], dtype=np.float32)

    probabilities = model.predict(model_input, verbose=0)[0]
    probability_by_class = {name: float(prob) for name, prob in zip(class_names, probabilities)}

    predicted_classes = [name for name in class_names if probability_by_class[name] >= class_thresholds[name]]
    if predicted_classes:
        summary = "Predicted: " + ", ".join(predicted_classes)
    else:
        summary = "No class passed its threshold."
    threshold_text = ", ".join(name + " " + str(class_thresholds[name]) for name in class_names)
    summary += "\n\nThresholds used: " + threshold_text

    return plot_ecg(filtered_signal), probability_by_class, summary


# --------------------------------------------------------------------------
# App layout
# --------------------------------------------------------------------------
description_text = (
    "Upload one 12-lead ECG as **numbers** (not an image): a `.npy` file, a `.csv` file, "
    "or a WFDB pair (`.dat` + `.hea` selected together). "
    "Classes: NORM = normal, MI = myocardial infarction, STTC = ST/T change, "
    "CD = conduction disturbance, HYP = hypertrophy.\n\n"
    "*Course project demo. Not a medical device and not for real diagnosis.*"
)

with gr.Blocks(title="ECG Classifier (CNN + Bi-LSTM)") as demo:
    gr.Markdown("# ECG Classifier: CNN + Bi-LSTM on PTB-XL")
    gr.Markdown(description_text)

    with gr.Row():
        with gr.Column():
            file_input = gr.File(
                label="ECG file(s)", file_count="multiple", file_types=[".npy", ".csv", ".dat", ".hea"]
            )
            sampling_rate_input = gr.Number(
                value=100, label="Sampling rate (Hz), used for .npy and .csv (WFDB reads it from the .hea)"
            )
            age_input = gr.Number(value=60, label="Age (only used if the model was trained with age/sex)")
            sex_input = gr.Radio(["Male", "Female"], value="Male", label="Sex (only used if trained with age/sex)")
            predict_button = gr.Button("Predict", variant="primary")
        with gr.Column():
            probabilities_output = gr.Label(num_top_classes=len(class_names), label="Class probabilities")
            summary_output = gr.Textbox(label="Result", lines=4)

    plot_output = gr.Plot(label="ECG")

    predict_button.click(
        predict_ecg,
        inputs=[file_input, sampling_rate_input, age_input, sex_input],
        outputs=[plot_output, probabilities_output, summary_output],
    )


if __name__ == "__main__":
    demo.launch(share=CONFIG["share_link"])