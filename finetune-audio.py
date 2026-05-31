"""Fine-tune audio model (Wav2Vec2 / HuBERT / WavLM) for irony detection"""

import random
import numpy as np
import pandas as pd
import librosa
import torch
from tqdm import tqdm
from dataclasses import dataclass
from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification,
    HubertForSequenceClassification,
    WavLMForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

TRAIN_PATH        = "./train/corpus_ironia_iberlef2026_train.csv"
AUDIO_MODEL_TYPE  = "wavlm"               # wav2vec2 | hubert | wavlm
OUTPUT_FOLDER     = "./WAVLM-LR-2E-5"
RANDOM_SEED       = 73918452
SAMPLE_RATE       = 16000

NUM_EPOCHS        = 3
LEARNING_RATE     = 2e-5
BATCH_SIZE        = 8
WEIGHT_DECAY      = 0.01
WARMUP_RATIO      = 0.1

LABEL2ID = {"no_ironia": 0, "ironia": 1}
ID2LABEL  = {v: k for k, v in LABEL2ID.items()}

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

def load_processor(model_type):
    model_type = model_type.lower()
    if model_type == "wav2vec2":
        return Wav2Vec2Processor.from_pretrained(BASE_MODELS[model_type])
    else:
        return Wav2Vec2FeatureExtractor.from_pretrained(BASE_MODELS[model_type])

def load_model(model_type):
    model_type = model_type.lower()
    model_class = AUDIO_MODEL_CLASSES[model_type]
    model = model_class.from_pretrained(
        BASE_MODELS[model_type],
        num_labels=2,
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        ignore_mismatched_sizes=True
    )
    model.freeze_feature_encoder()
    return model

# Set seed
def set_fixed_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class DataCollatorForAudioClassification:
    processor: Wav2Vec2FeatureExtractor
    padding: bool = True

    def __call__(self, features):
        input_values = [{"input_values": f["input_values"]} for f in features]
        labels = [f["label"] for f in features]
        batch = self.processor.pad(
            input_values,
            padding=self.padding,
            return_tensors="pt"
        )
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch

def load_audio(id, split="train"):
    path = f"./{split}/audios_flac/{id}.flac"
    data, _ = librosa.load(path, sr=SAMPLE_RATE)
    return data


def create_dataset(df, split="train"):
    audio_arrays = []
    labels = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {split} audio"):
        audio = load_audio(row["id"], split=split)
        audio_arrays.append(audio)
        labels.append(row["label"])

    return Dataset.from_dict({"audio": audio_arrays, "label": labels})


def make_tokenize_fn(processor):
    def tokenize(batch):
        inputs = processor(
            batch["audio"],
            sampling_rate=SAMPLE_RATE,
            return_tensors="np",
            padding=False,
            truncation=True,
            max_length=SAMPLE_RATE * 10
        )
        batch["input_values"] = inputs.input_values[0]
        return batch
    return tokenize


def compute_metrics(pred):
    y_true = pred.label_ids
    y_pred = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro"
    )
    acc = accuracy_score(y_true, y_pred)
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}


if __name__ == "__main__":

    set_fixed_seed(RANDOM_SEED)

    print(f"Audio model type: {AUDIO_MODEL_TYPE}")
    print(f"Base model: {BASE_MODELS[AUDIO_MODEL_TYPE]}")

    # Load processor and model
    processor = load_processor(AUDIO_MODEL_TYPE)
    model     = load_model(AUDIO_MODEL_TYPE)

    # Load dataset
    df = pd.read_csv(TRAIN_PATH)
    df["label"] = df["label"].map(LABEL2ID)

    # Split
    df_train, df_val = train_test_split(
        df, test_size=0.2, random_state=RANDOM_SEED
    )
    print(f"Train: {len(df_train)} | Validation: {len(df_val)}")

    # Load audio
    print("\nLoading audio files...")
    train_dataset = create_dataset(df_train, split="train")
    val_dataset   = create_dataset(df_val,   split="train")

    # Tokenize
    print("\nTokenizing...")
    tokenize_fn   = make_tokenize_fn(processor)
    train_dataset = train_dataset.map(tokenize_fn, batched=False)
    val_dataset   = val_dataset.map(tokenize_fn,   batched=False)

    train_dataset = train_dataset.remove_columns(["audio"])
    val_dataset   = val_dataset.remove_columns(["audio"])

    # Collator
    data_collator = DataCollatorForAudioClassification(processor=processor)

    # Training args
    args = TrainingArguments(
        output_dir=f"./results_{AUDIO_MODEL_TYPE}",
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=1,
        remove_unused_columns=False,
        max_grad_norm=1.0,
        fp16=torch.cuda.is_available(),
        seed=RANDOM_SEED,
        data_seed=RANDOM_SEED,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        data_collator=data_collator
    )

    print(f"\nStarting training ({AUDIO_MODEL_TYPE})...")
    trainer.train()

    trainer.save_model(OUTPUT_FOLDER)
    processor.save_pretrained(OUTPUT_FOLDER)

    print(f"\nModel saved to: {OUTPUT_FOLDER}")

    results = trainer.evaluate()
    print(results)