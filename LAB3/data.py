"""Uploaded CSV, immutable grouped split, and model-specific cached tokenization."""
import collections
import csv
import hashlib
import html
import re
from functools import partial

import numpy as np
import torch
from torch.utils.data import Dataset

from metrics import BASE, CLASSES, file_hash, fingerprint, save_json, save_torch
from model import CLASSIFIER_CONFIG, LM_CONFIG

CSV_PATH = BASE / 'data/IMDB_Film_Dataset.csv'
SPLIT_PATH = BASE / 'data/splits.npz'
PREPARED = BASE / 'data/prepared'
SOURCE_SHA = 'dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2'


def clean(text):
    return ' '.join(re.sub(r'<br\s*/?>', ' ', html.unescape(text), flags=re.I).split())


class Corpus:
    """Đọc CSV gốc, xác thực nhãn và split; không chia lại dữ liệu."""

    def __init__(self):
        if file_hash(CSV_PATH) != SOURCE_SHA:
            raise ValueError('Uploaded CSV changed; review data specification first')
        with CSV_PATH.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ['review', 'sentiment']:
                raise ValueError('Invalid CSV schema')
            rows = list(reader)
        if len(rows) != 50000 or any(r['sentiment'] not in ['negative', 'positive'] or not r['review'].strip() for r in rows):
            raise ValueError('Invalid uploaded corpus')
        self.raw = [r['review'] for r in rows]
        self.texts = [clean(t) for t in self.raw]
        self.labels = np.array([int(r['sentiment'] == 'positive') for r in rows], dtype=np.int64)
        with np.load(SPLIT_PATH, allow_pickle=False) as saved:
            self.splits = {name: saved[key].copy() for name, key in
                           [('train', 'train_indices'), ('validation', 'val_indices'), ('test', 'test_indices')]}
            expected = str(saved['source_text_sha256'])
        joined = np.concatenate(list(self.splits.values()))
        if not np.array_equal(np.sort(joined), np.arange(50000)):
            raise ValueError('Split indices overlap or miss rows')
        keys = [hashlib.sha256(t.casefold().encode()).hexdigest() for t in self.texts]
        if hashlib.sha256('\n'.join(keys).encode()).hexdigest() != expected:
            raise ValueError('Split text fingerprint differs')
        ownership = {}
        for (name, indices), size in zip(self.splits.items(), [40000, 5000, 5000]):
            if len(indices) != size or not np.array_equal(np.bincount(self.labels[indices], minlength=2), [size // 2] * 2):
                raise ValueError('Wrong split/class counts')
            for i in indices:
                if ownership.setdefault(keys[i], name) != name:
                    raise ValueError('Duplicate group crosses splits')
        self.fingerprint = dict(csv_sha256=SOURCE_SHA, split_sha256=file_hash(SPLIT_PATH))


class WordPieceDataset(Dataset):
    """Token IDs/attention mask được cache riêng theo split và max_length."""

    def __init__(self, corpus, indices, tokenizer, length):
        self.indices = np.asarray(indices)
        self.labels = corpus.labels[self.indices]
        self.length = length
        key = fingerprint(dict(corpus.fingerprint, indices=self.indices.tolist(), length=length,
                               tokenizer=tokenizer.name_or_path))
        path = PREPARED / f'wordpiece_{key[:16]}.pt'
        if path.exists():
            self.encoded = torch.load(path, map_location='cpu', weights_only=True)
        else:
            chunks = collections.defaultdict(list)
            for start in range(0, len(self.indices), 512):
                texts = [corpus.texts[i] for i in self.indices[start:start + 512]]
                encoded = tokenizer(texts, truncation=True, max_length=length,
                                    padding='max_length', return_tensors='pt')
                for k in ['input_ids', 'attention_mask']:
                    chunks[k].append(encoded[k])
            self.encoded = {k: torch.cat(v) for k, v in chunks.items()}
            save_torch(path, self.encoded)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.encoded.items()}, 'labels': torch.tensor(self.labels[i])}


def fastai_tokens(corpus):
    """Tokenize bằng fastai; vocabulary chỉ fit trên train."""
    from fastai.text.all import tokenize_texts, make_vocab
    key = fingerprint(dict(corpus.fingerprint, tokenizer='fastai_spacy_en',
                      min_freq=3, max_vocab=60000))
    path = PREPARED / f'fastai_{key[:16]}.pt'
    if path.exists():
        return torch.load(path, map_location='cpu', weights_only=False)
    tokens = tokenize_texts(corpus.texts, n_workers=0)
    counter = collections.Counter(t for i in corpus.splits['train'] for t in tokens[i])
    vocab = list(make_vocab(counter, min_freq=3, max_vocab=60000))
    mapping = {t: i for i, t in enumerate(vocab)}
    ids = [torch.tensor([mapping.get(t, 0) for t in review], dtype=torch.long) for review in tokens]
    result = dict(vocab=vocab, ids=ids, fingerprint=key,
                  pad_idx=mapping['xxpad'], unk_idx=mapping['xxunk'])
    save_torch(path, result)
    save_json(PREPARED / 'fastai_metadata.json', dict(fingerprint=key, vocab_size=len(vocab),
                                                      train_fit_vocabulary_only=True, pad_idx=result['pad_idx'], unk_idx=result['unk_idx']))
    return result


def classification_loader(corpus, cached, indices, batch_size, *, shuffle=False,
                          device=None, include_indices=False):
    """Một cách padding/sắp batch cho train, validation và test ULMFiT."""
    from fastai.text.all import SortedDL, pad_input_chunk

    samples = []
    for index in indices:
        sample = (cached['ids'][index], int(corpus.labels[index]))
        if include_indices:
            sample += (int(index),)
        samples.append(sample)
    collate = partial(
        pad_input_chunk, pad_idx=cached['pad_idx'], seq_len=CLASSIFIER_CONFIG['seq_len']
    )
    return SortedDL(
        samples, bs=batch_size, shuffle=shuffle,
        res=[len(sample[0]) for sample in samples], before_batch=collate,
        num_workers=0, device=device,
    )


def fastai_loaders(corpus, cached, lm=False, device='cpu', train_indices=None,
                   val_indices=None, batch_size=16, eval_batch_size=None):
    """Chỉ tạo loader train/validation; LM có stream văn bản riêng."""
    from fastai.text.all import DataLoaders, LMDataLoader
    from fastcore.foundation import L
    train_idx = corpus.splits['train'] if train_indices is None else train_indices
    val_idx = corpus.splits['validation'] if val_indices is None else val_indices
    ids, vocab = cached['ids'], cached['vocab']
    if eval_batch_size is None:
        eval_batch_size = 16 if lm else 32
    if lm:
        train = LMDataLoader([ids[i] for i in train_idx], bs=batch_size,
                             seq_len=LM_CONFIG['seq_len'], shuffle=True, num_workers=0)
        valid = LMDataLoader([ids[i] for i in val_idx], bs=eval_batch_size,
                             seq_len=LM_CONFIG['seq_len'], shuffle=False, num_workers=0)
    else:
        train = classification_loader(corpus, cached, train_idx, batch_size, shuffle=True)
        valid = classification_loader(corpus, cached, val_idx, eval_batch_size)
    dls = DataLoaders(train, valid, device=torch.device(device))
    dls.vocab = vocab if lm else L([vocab, CLASSES])
    dls.c = len(vocab) if lm else 2
    return dls


def main():
    from model import hf_tokenizer
    corpus = Corpus()
    print('Verified uploaded CSV and saved 40000/5000/5000 split', flush=True)
    cached = fastai_tokens(corpus)
    print(f'Prepared fastai vocabulary: {len(cached["vocab"])} tokens', flush=True)
    for length in [256, 512]:
        for name in ['train', 'validation']:
            WordPieceDataset(corpus, corpus.splits[name], hf_tokenizer(), length)
        print(f'Prepared DistilBERT train/validation: {length}', flush=True)


if __name__ == '__main__':
    main()
