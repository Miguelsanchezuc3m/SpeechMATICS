"""Inferencia ensemble ponderado: BETO + Audio model"""

import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn.functional as F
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

BETO_MODEL_PATH  = "./TASK1-BETO-1E-5"
AUDIO_MODEL_PATH = "./HUBERT-LR-2E-5"
AUDIO_MODEL_TYPE = "HUBERT"          # wav2vec2 | hubert | wavlm
TEST_PATH        = "./test/corpus_ironia_iberlef2026_test.csv"

W_BETO  = 0.65                    # ← cambia por el valor que dé el script de búsqueda
W_AUDIO = 1 - W_BETO

MAX_LENGTH  = 48
SAMPLE_RATE = 16000

ID2LABEL = {0: "no_ironia", 1: "ironia"}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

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

    if model_type == "wav2vec2":
        processor = Wav2Vec2Processor.from_pretrained(BASE_MODELS[model_type])
    else:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(BASE_MODELS[model_type])

    model_class = AUDIO_MODEL_CLASSES[model_type]
    model = model_class.from_pretrained(model_path, local_files_only=True)
    model = model.eval().to(device)

    return processor, model

print("Loading BETO...")
beto_tokenizer = AutoTokenizer.from_pretrained("dccuchile/bert-base-spanish-wwm-cased")
beto_model = AutoModelForSequenceClassification.from_pretrained(
    BETO_MODEL_PATH, local_files_only=True
).eval().to(device)

audio_processor, audio_model = load_audio_model(AUDIO_MODEL_PATH, AUDIO_MODEL_TYPE)


test_df = pd.read_csv(TEST_PATH)
print(f"Test set size: {len(test_df)} examples")

print("\nGenerating Task 1 predictions + BETO probs...")

predictions_t1 = []
beto_probs     = []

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

    probs = F.softmax(outputs.logits, dim=-1).squeeze().cpu().numpy()
    beto_probs.append(probs)
    predictions_t1.append(ID2LABEL[probs.argmax()])

beto_probs = np.array(beto_probs)  # (n, 2)

print(f"\nExtracting audio probs ({AUDIO_MODEL_TYPE})...")

audio_probs = []

for id in tqdm(test_df["id"]):
    path = f"./test/audios_flac/{id}.flac"

    data, _ = librosa.load(path, sr=SAMPLE_RATE)

    inputs = audio_processor(
        data, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = audio_model(**inputs)

    probs = F.softmax(outputs.logits, dim=-1).squeeze().cpu().numpy()
    audio_probs.append(probs)

audio_probs = np.array(audio_probs)  # (n, 2)


# Ensemble
print(f"\nEnsemble (w_beto={W_BETO}, w_audio={W_AUDIO})...")

combined = W_BETO * beto_probs + W_AUDIO * audio_probs
predictions_t2 = [ID2LABEL[p] for p in combined.argmax(axis=1)]

# Save model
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
