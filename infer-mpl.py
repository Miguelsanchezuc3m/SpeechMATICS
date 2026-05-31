"""Predictions for task 1 (BETO) and task 2 (BETO + Audio embeddings + MLP)"""

import os
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import joblib
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Wav2Vec2Processor,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification,
    HubertForSequenceClassification,
    WavLMForSequenceClassification
)

BETO_MODEL_PATH = "./TASK1-BETO-1E-5"
AUDIO_MODEL_PATH = "./WAVLM-LR-2E-5"
AUDIO_MODEL_TYPE = "wavlm"                    # wav2vec2 | hubert | wavlm
MLP_PATH = "./TASK2-BETO-WAVLM-MLP-CLEAN/best_mlp.pt"
SCALER_PATH = "./TASK2-BETO-WAVLM-MLP-CLEAN/task2_scaler.pkl"
TEST_PATH = "./test/corpus_ironia_iberlef2026_test.csv"

MODEL_NAME = 'dccuchile/bert-base-spanish-wwm-cased'
MAX_LENGTH = 48
N_NEURONS = 256

ID2LABEL_T1 = {0: "no_ironia", 1: "ironia"}
ID2LABEL_T2 = {0: "no_ironia", 1: "ironia"}

SAMPLE_RATE = 16000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# MLP
class MultimodalMLP(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256, num_classes=2, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        return self.net(x)


AUDIO_MODEL_CLASSES = {
    "wav2vec2": Wav2Vec2ForSequenceClassification,
    "hubert":   HubertForSequenceClassification,
    "wavlm":    WavLMForSequenceClassification,
}

BASE_MODELS = {
    "wav2vec2": "facebook/wav2vec2-base",
    "hubert":   "facebook/hubert-base-ls960",
    "wavlm":    "microsoft/wavlm-base",
}

def load_audio_model(model_path, model_type="wav2vec2"):
    model_type = model_type.lower()
    print(f"Loading audio model ({model_type}) from {model_path}...")

    # Wav2Vec2 usa Processor; HuBERT y WavLM usan FeatureExtractor
    if model_type == "wav2vec2":
        processor = Wav2Vec2Processor.from_pretrained(BASE_MODELS[model_type])
    else:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(BASE_MODELS[model_type])

    model_class = AUDIO_MODEL_CLASSES[model_type]
    model = model_class.from_pretrained(model_path, local_files_only=True)
    model = model.eval().to(device)

    return processor, model

# Load models
print("Loading BETO...")
beto_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
beto_model = AutoModelForSequenceClassification.from_pretrained(
    BETO_MODEL_PATH,
    local_files_only=True
)
beto_model.eval().to(device)

audio_processor, audio_model = load_audio_model(AUDIO_MODEL_PATH, AUDIO_MODEL_TYPE)

print("Loading MLP and scaler...")
scaler = joblib.load(SCALER_PATH)

mlp_model = MultimodalMLP(input_dim=1536, hidden_dim=N_NEURONS, dropout=0.4).to(device)
mlp_model.load_state_dict(torch.load(MLP_PATH, map_location=device))
mlp_model.eval()

# Load test data
test_df = pd.read_csv(TEST_PATH)
print(f"Test set size: {len(test_df)} examples")

# Task 1
print("\nGenerating Task 1 predictions (BETO)...")

predictions_t1 = []
for text in tqdm(test_df["transcripcion"]):
    inputs = beto_tokenizer(
        str(text),
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = beto_model(**inputs)

    pred = outputs.logits.argmax(-1).item()
    predictions_t1.append(ID2LABEL_T1[pred])

# Extract features for task 2
print("\nExtracting text features (BETO CLS embedding)...")

text_features = []
for text in tqdm(test_df["transcripcion"]):
    inputs = beto_tokenizer(
        str(text),
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = beto_model(**inputs, output_hidden_states=True)

    embedding = outputs.hidden_states[-1][:, 0, :].squeeze().cpu().numpy()
    text_features.append(embedding)

text_features = np.array(text_features)  # (n, 768)

print(f"\nExtracting audio embeddings ({AUDIO_MODEL_TYPE})...")

audio_features = []
for id in tqdm(test_df["id"]):
    path = f"./test/audios_flac/{id}.flac"

    data, _ = librosa.load(path, sr=SAMPLE_RATE)

    inputs = audio_processor(
        data,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = audio_model(**inputs, output_hidden_states=True)

    hidden_states = outputs.hidden_states[-1]  # (1, T, 768)
    embedding = hidden_states.mean(dim=1).squeeze().cpu().numpy()  # (768,)
    audio_features.append(embedding)

audio_features = np.array(audio_features)  # (n, 768)

# MLP infer
print("\nGenerating Task 2 predictions (MLP)...")

x_test = np.concatenate((text_features, audio_features), axis=1)  # (n, 1536)
x_test = scaler.transform(x_test)

x_test_t = torch.tensor(x_test, dtype=torch.float32).to(device)

with torch.no_grad():
    logits = mlp_model(x_test_t)
    predictions_t2_ids = logits.argmax(-1).cpu().numpy()

predictions_t2 = [ID2LABEL_T2[p] for p in predictions_t2_ids]

# Save results
test_df["label_t1"] = predictions_t1
test_df["label_t2"] = predictions_t2

output_df = test_df[["id", "label_t1", "label_t2"]]
output_df.to_csv("predictions.csv", index=False, header=False)

print("\nDone! predictions.csv saved.")

print("\nTask 1 distribution:")
print(output_df["label_t1"].value_counts())

print("\nTask 2 distribution:")
print(output_df["label_t2"].value_counts())

diff = (output_df["label_t1"] != output_df["label_t2"]).sum()
print(f"\nEjemplos donde t1 y t2 difieren: {diff} de {len(output_df)}")