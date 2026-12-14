"""Select two Banking77 intent classifiers on validation macro F1, then score test."""

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from torch import nn

from banking import SHA256, load, normalize
from benchmark import digest

SEED = 42
WIDTH = 48
BATCH = 64


def split_data(train, test):
    held_out = [(normalize(r["text"]), r["category"]) for r in test]
    reserved = {text for text, _ in held_out}
    counts = Counter(normalize(r["text"]) for r in train)
    pool = []
    for row in train:
        text = normalize(row["text"])
        if text and counts[text] == 1 and text not in reserved:
            pool.append((text, row["category"]))
    fit, validation = train_test_split(
        pool, test_size=0.2, stratify=[label for _, label in pool], random_state=SEED
    )
    return fit, validation, held_out


def vocabulary(texts):
    words = sorted({word for text in texts for word in text.split()})
    return {word: i for i, word in enumerate(words, 2)}


def encode(texts, vocab):
    tokens = torch.zeros((len(texts), WIDTH), dtype=torch.long)
    for i, text in enumerate(texts):
        ids = [vocab.get(w, 1) for w in text.split()[:WIDTH]]
        tokens[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return tokens


class TextCNN(nn.Module):
    def __init__(self, vocab_size, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(64, 96, k) for k in (1, 2, 3))
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(288, n_classes))

    def forward(self, tokens):
        x = self.embedding(tokens).transpose(1, 2)
        features = [conv(x).relu().amax(dim=2) for conv in self.filters]
        return self.classifier(torch.cat(features, dim=1))


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(BATCH)]).numpy()


def select_cnn(x, y, val_x, val_y, vocab_size, n_classes):
    model = TextCNN(vocab_size, n_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    targets = torch.as_tensor(y)
    history = []
    for epoch in range(1, 21):
        model.train()
        for ids in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[ids]), targets[ids])
            loss.backward()
            optimizer.step()
        score = float(f1_score(val_y, predict(model, val_x), average="macro"))
        if not history or score > max(history):
            best = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        history.append(score)
        print(f"epoch {epoch} validation macro F1: {score:.4f}", flush=True)
        if epoch - best_epoch >= 4:
            break
    model.load_state_dict(best)
    return model, {"epoch": best_epoch, "validation_macro_f1": history}


def select_svm(texts, y, val_texts, val_y):
    scores = {}
    for c in (0.1, 1, 10):
        model = make_pipeline(
            TfidfVectorizer(
                token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), sublinear_tf=True
            ),
            LinearSVC(C=c, random_state=SEED, max_iter=5000),
        ).fit(texts, y)
        score = float(f1_score(val_y, model.predict(val_texts), average="macro"))
        if not scores or score > max(scores.values()):
            best = model
            best_c = c
        scores[str(c)] = score
    return best, {"C": best_c, "validation_macro_f1": scores}


def measure(truth, predictions, labels):
    report = classification_report(
        truth, predictions, target_names=labels, output_dict=True, zero_division=0
    )
    errors = Counter((a, b) for a, b in zip(truth, predictions) if a != b)
    return {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {name: report[name] for name in labels},
        "confusions": [
            [labels[i], labels[j], count] for (i, j), count in errors.most_common()
        ],
    }


def run():
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    train, validation, test = split_data(load("train"), load("test"))
    labels = sorted({label for _, label in train})
    indices = {name: i for i, name in enumerate(labels)}

    def unpack(rows):
        return [text for text, _ in rows], np.array(
            [indices[label] for _, label in rows]
        )

    texts, y = unpack(train)
    val_texts, val_y = unpack(validation)
    vocab = vocabulary(texts)
    svm, baseline = select_svm(texts, y, val_texts, val_y)
    cnn, encoder = select_cnn(
        encode(texts, vocab),
        y,
        encode(val_texts, vocab),
        val_y,
        len(vocab) + 2,
        len(labels),
    )
    choice = (
        "cnn"
        if max(encoder["validation_macro_f1"])
        > max(baseline["validation_macro_f1"].values())
        else "svm"
    )
    test_texts, test_y = unpack(test)
    baseline["test"] = measure(test_y, svm.predict(test_texts), labels)
    encoder["test"] = measure(test_y, predict(cnn, encode(test_texts, vocab)), labels)
    return {
        "source_sha256": SHA256,
        "versions": {
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "seed": SEED,
        "splits": {
            name: {"size": len(rows), "sha256": digest(rows)}
            for name, rows in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            )
        },
        "selected_on_validation": choice,
        "svm": baseline,
        "cnn": encoder,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new path to preserve prior runs")
    report = run()
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
