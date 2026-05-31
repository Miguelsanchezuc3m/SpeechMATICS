import os
import numpy as np
import pandas as pd
import librosa
import torch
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
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

TRAIN_PATH = "./train/corpus_ironia_iberlef2026_train.csv"
TASK1_MODEL = os.path.abspath("./TASK1-BETO-1E-5")

AUDIO_MODEL_PATH = os.path.abspath("./HUBERT-LR-2E-5")
AUDIO_MODEL_TYPE = "hubert"          # wav2vec2 | hubert | wavlm

OUTPUT_FOLDER = "./TASK2-BETO-HUBERT-SVM-CLEAN"

MAX_LENGTH = 48
SAMPLE_RATE = 16000
RANDOM_SEED = 73918452
LAYER = -1

LABEL2ID = {"no_ironia": 0, "ironia": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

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
    print(f"Loading audio model ({model_type})...")

    if model_type == "wav2vec2":
        processor = Wav2Vec2Processor.from_pretrained(BASE_MODELS[model_type])
    else:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(BASE_MODELS[model_type])

    model_class = AUDIO_MODEL_CLASSES[model_type]
    model = model_class.from_pretrained(model_path, local_files_only=True)
    model = model.eval().to(device)

    return processor, model

# Load both models
print(f"Loading BETO from {TASK1_MODEL}")
beto_tokenizer = AutoTokenizer.from_pretrained(
    'dccuchile/bert-base-spanish-wwm-cased',
    local_files_only=False
)
beto_model = AutoModelForSequenceClassification.from_pretrained(
    TASK1_MODEL,
    local_files_only=True
).eval().to(device)

audio_processor, audio_model = load_audio_model(AUDIO_MODEL_PATH, AUDIO_MODEL_TYPE)

# Text features
def get_text_features(texts):
    all_logits = []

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
            outputs = beto_model(**inputs)

        logits = outputs.logits.squeeze().cpu().numpy()
        all_logits.append(logits)

    return np.array(all_logits)

# Audio features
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

        hidden_states = outputs.hidden_states[LAYER]  # (1, T, D)
        embedding = hidden_states.mean(dim=1).squeeze().cpu().numpy()
        X.append(embedding)

    return np.array(X)


if __name__ == "__main__":

    df = pd.read_csv(TRAIN_PATH)
    print(f"Dataset size: {len(df)}")

    y = df["label"].map(LABEL2ID).values

    df_train, df_val, y_train, y_val = train_test_split(
        df, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    print(f"Train: {len(df_train)} | Val: {len(df_val)}")

    # Train features
    print("\nExtracting train features...")
    text_train  = get_text_features(df_train["transcripcion"].tolist())
    audio_train = get_audio_features(df_train)

    x_train = np.concatenate((text_train, audio_train), axis=1)

    print(f"Train shape: {x_train.shape}")

    # Validation features
    print("\nExtracting validation features...")
    text_val  = get_text_features(df_val["transcripcion"].tolist())
    audio_val = get_audio_features(df_val)

    x_val = np.concatenate((text_val, audio_val), axis=1)

    print(f"Val shape: {x_val.shape}")

    # Scaling
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val   = scaler.transform(x_val)  # solo transform, nunca fit

    # SVM
    print("\nGrid Search...")

    param_grid = {
        'C': [1, 10, 100, 1000],
        'gamma': ['scale', 'auto', 0.01, 0.001],
        'kernel': ['rbf']
    }

    grid = GridSearchCV(
        SVC(class_weight='balanced'),
        param_grid,
        refit=True,
        verbose=2,
        cv=5,
        scoring='f1_macro',
        n_jobs=-1
    )

    grid.fit(x_train, y_train)

    print(f"\nBest params: {grid.best_params_}")
    print(f"Best CV F1 (train): {grid.best_score_:.4f}")

    # Evaluation
    y_pred_val = grid.predict(x_val)
    _, _, f1_val, _ = precision_recall_fscore_support(
        y_val, y_pred_val, average="macro"
    )
    acc_val = accuracy_score(y_val, y_pred_val)

    print(f"\nVal F1: {f1_val:.4f}")
    print(f"Val Acc: {acc_val:.4f}")

    # Save model
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    joblib.dump(grid,   os.path.join(OUTPUT_FOLDER, "task2_svm.pkl"))
    joblib.dump(scaler, os.path.join(OUTPUT_FOLDER, "task2_scaler.pkl"))

    print(f"\nSaved in {OUTPUT_FOLDER}")