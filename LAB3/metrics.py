"""Shared paths, provenance, metrics and atomic artifact I/O for LAB3."""
import csv
import hashlib
import importlib.metadata
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

BASE = Path(__file__).resolve().parent
RUNS = ('ulmfit', 'distilbert_256', 'distilbert_512')
CLASSES = ['negative', 'positive']


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                   allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def tensor_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def classification(y, probabilities, loss=None):
    """Metrics trên toàn tập, không trung bình F1 của từng batch."""
    labels = np.asarray(y, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (probabilities.shape != (len(labels), 2) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()):
        raise ValueError('Invalid probability matrix')
    if not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError('Probabilities do not sum to one')
    predictions = probabilities.argmax(1)
    report = classification_report(
        labels, predictions, labels=[0, 1], target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    macro = report['macro avg']
    return dict(
        samples=len(labels), loss=loss, accuracy=float((predictions == labels).mean()),
        precision_macro=macro['precision'], recall_macro=macro['recall'],
        f1_macro=macro['f1-score'], per_class={name: report[name] for name in CLASSES},
        confusion_matrix=confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    )


def classification_cm(cm, loss):
    """Cùng metrics/schema, dùng confusion matrix tích lũy khi train."""
    confusion = np.asarray(cm, dtype=np.int64)
    true_positives = confusion.diagonal()
    total = int(confusion.sum())
    support, predicted = confusion.sum(1), confusion.sum(0)
    precision = np.divide(true_positives, predicted, out=np.zeros(2), where=predicted != 0)
    recall = np.divide(true_positives, support, out=np.zeros(2), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(2), where=precision + recall != 0)
    per_class = {}
    for index, name in enumerate(CLASSES):
        per_class[name] = {
            'precision': float(precision[index]),
            'recall': float(recall[index]),
            'f1-score': float(f1[index]),
            'support': int(support[index]),
        }
    return dict(
        samples=total, loss=loss, accuracy=float(true_positives.sum() / total),
        precision_macro=float(precision.mean()), recall_macro=float(recall.mean()),
        f1_macro=float(f1.mean()), per_class=per_class, confusion_matrix=confusion.tolist(),
    )


def versions():
    return {name: importlib.metadata.version(name) for name in
            ['torch', 'fastai', 'fastcore', 'transformers', 'accelerate', 'spacy', 'numpy', 'tokenizers']}


def device_for(name='auto'):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
