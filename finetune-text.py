"""Train model for task 1"""
import random
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, set_seed
from datasets import load_dataset, DatasetDict, Value
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from collections import Counter

import transformers
print(transformers.__version__)

TRAIN_PATH = "./train/corpus_ironia_iberlef2026_train.csv"
MODEL_NAME = 'dccuchile/bert-base-spanish-wwm-cased' # BETO
#MODEL_NAME = 'bertin-project/bertin-roberta-base-spanish' # RoBERTa/BERTIN
#MODEL_NAME = 'BSC-LT/MrBERT-es'
RANDOM_SEED = 73918452
MAX_LENGTH = 48

LABEL2ID = {
    "no_ironia": 0,
    "ironia": 1
}
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)

def set_fixed_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def encode_labels(example):
    """Encodes the labels into numbers (no_ironia -> 0, ironia -> 1)"""
    label = str(example["label"]).strip().lower()
    example["label"] = int(LABEL2ID[label])
    return example

def create_validation_split():
    """Divide dataset into training + validation split and encode labels into 0 and 1"""
    data_files = {"train": TRAIN_PATH}
    dict_dataset = load_dataset("csv", data_files=data_files)
    dict_dataset = dict_dataset.map(encode_labels, load_from_cache_file=False)

    # Delete id column, no semantic value
    dict_dataset = dict_dataset.remove_columns(["id"])

    dict_dataset = dict_dataset.cast_column("label", Value("int64"))

    dict_dataset = dict_dataset["train"].train_test_split(test_size=0.2, seed=RANDOM_SEED)

    out = DatasetDict({
        "train": dict_dataset["train"],
        "validation": dict_dataset["test"]
    })

    return out

def tokenize(batch):
    """Tokenizes dataset"""
    return TOKENIZER(
        batch["transcripcion"], 
        padding="max_length", 
        truncation=True, 
        max_length=MAX_LENGTH
    )    

def compute_metrics(pred):
    y_true = pred.label_ids
    y_pred = pred.predictions.argmax(-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro"
    )

    acc = accuracy_score(y_true, y_pred)

    print("Pred distribution:", Counter(y_pred))
    print("True distribution:", Counter(y_true))

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

if __name__ == "__main__":

    set_fixed_seed(RANDOM_SEED)
    # Create validation split and encode labels (no_ironia and ironia) into 0 and 1
    dataset = create_validation_split()

    tokenized_dataset = dataset.map(tokenize, batched=True)
    tokenized_dataset.set_format("torch")

    print(tokenized_dataset["train"]["label"])

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2 # 0 (no_ironia) and 1 (ironia)
    )

    # Hiperparameters election
    args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=5,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        save_total_limit=1,
        logging_dir="./logs",
        seed=RANDOM_SEED,
        data_seed=RANDOM_SEED,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    # Train model
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset = tokenized_dataset["train"],
        eval_dataset = tokenized_dataset["validation"],
        compute_metrics = compute_metrics
    )
    
    trainer.train()
    trainer.save_model("./best_model")

    # Evaluation
    results = trainer.evaluate()
    print(results)

