"""Train MLP for task 2 - Multimodal (embeddings texto + embeddings audio) sin leakage"""

import os
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import joblib
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Wav2Vec2Processor,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification,
    HubertForSequenceClassification,
    WavLMForSequenceClassification
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

TRAIN_PATH = "./train/corpus_ironia_iberlef2026_train.csv"
TASK1_MODEL = "./TASK1-BETO-1E-5"

AUDIO_MODEL_PATH = "./WAVLM-LR-2E-5"
AUDIO_MODEL_TYPE = "wavlm"              # wav2vec2 | hubert | wavlm

OUTPUT_FOLDER = "./TASK2-BETO-WAVLM-MLP-CLEAN"

MAX_LENGTH    = 48
RANDOM_SEED   = 73918452
BATCH_SIZE    = 32
NUM_EPOCHS    = 30
LEARNING_RATE = 1e-5
WEIGHT_DECAY  = 0.01
DROPOUT       = 0.4
N_NEURONS     = 256

LABEL2ID = {"no_ironia": 0, "ironia": 1}
ID2LABEL  = {v: k for k, v in LABEL2ID.items()}

SAMPLE_RATE = 16000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class MultimodalMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_classes=2, dropout=0.4):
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
    print(f"Loading audio model ({model_type})...")

    if model_type == "wav2vec2":
        processor = Wav2Vec2Processor.from_pretrained(BASE_MODELS[model_type])
    else:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(BASE_MODELS[model_type])

    model_class = AUDIO_MODEL_CLASSES[model_type]
    model = model_class.from_pretrained(model_path, local_files_only=True)
    model = model.eval().to(device)

    return processor, model

# Load BETO
print(f"Loading BETO from {TASK1_MODEL}")
beto_tokenizer = AutoTokenizer.from_pretrained(
    "dccuchile/bert-base-spanish-wwm-cased"
)
beto_model = AutoModelForSequenceClassification.from_pretrained(
    TASK1_MODEL,
    local_files_only=True
).eval().to(device)

# Load audio model
audio_processor, audio_model = load_audio_model(AUDIO_MODEL_PATH, AUDIO_MODEL_TYPE)

# Get embeddings
def get_text_features(texts):
    all_embeddings = []

    for text in tqdm(texts, desc="BETO features"):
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

        embedding = outputs.hidden_states[-1][:, 0, :].squeeze().cpu().numpy()  # CLS (768,)
        all_embeddings.append(embedding)

    return np.array(all_embeddings)  # (n, 768)

def get_audio_features(df, split="train"):
    X = []

    for id in tqdm(df["id"], desc=f"Audio features ({split})"):
        path = f"./{split}/audios_flac/{id}.flac"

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

        hidden_states = outputs.hidden_states[-1]  # (1, T, D)
        embedding = hidden_states.mean(dim=1).squeeze().cpu().numpy()
        X.append(embedding)

    return np.array(X)  # (n, 768)


if __name__ == "__main__":
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    df = pd.read_csv(TRAIN_PATH)
    print(f"Dataset size: {len(df)}")

    y = df["label"].map(LABEL2ID).values

    df_train, df_val, y_train, y_val = train_test_split(
        df, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    print(f"Train: {len(df_train)} | Val: {len(df_val)}")

    print("\nExtracting train features...")
    text_train  = get_text_features(df_train["transcripcion"].tolist())
    audio_train = get_audio_features(df_train)
    X_train = np.concatenate((text_train, audio_train), axis=1)  # (n, 1536)
    input_dim = X_train.shape[1]
    print(f"Train shape: {X_train.shape}")

    print("\nExtracting validation features...")
    text_val  = get_text_features(df_val["transcripcion"].tolist())
    audio_val = get_audio_features(df_val)
    X_val = np.concatenate((text_val, audio_val), axis=1)  # (n, 1536)
    print(f"Val shape: {X_val.shape}")

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    # Tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Model
    model = MultimodalMLP(
        input_dim=input_dim,  # 1536
        hidden_dim=N_NEURONS,
        dropout=DROPOUT
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss()

    best_f1    = 0.0
    best_epoch = 0

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    best_model_path = os.path.join(OUTPUT_FOLDER, "best_mlp.pt")

    print("\nTraining MLP...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t.to(device)).argmax(-1).cpu().numpy()

        _, _, f1, _ = precision_recall_fscore_support(
            y_val, val_preds, average="macro"
        )
        acc = accuracy_score(y_val, val_preds)

        print(f"Epoch {epoch+1}/{NUM_EPOCHS} — Val F1: {f1:.4f} | Val Acc: {acc:.4f}")

        if f1 > best_f1:
            best_f1    = f1
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)
            print(f"  ✓ Best model saved (F1: {best_f1:.4f})")

    print(f"\nBest Val F1: {best_f1:.4f} at epoch {best_epoch}")

    joblib.dump(scaler, os.path.join(OUTPUT_FOLDER, "task2_scaler.pkl"))
    print("Saved scaler + best model")