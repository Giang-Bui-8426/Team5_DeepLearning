"""IMDB sentiment EDA: tokenizer coverage, truncation, padding and leakage.

python LAB3/EDA.py  # reads LAB3/data/IMDB_Film_Dataset.csv; no downloads
Uses the offline report conventions of LAB1/EDA.py; no LAB runtime imports.
"""
import argparse
import base64
import collections
import csv
import hashlib
import html
import importlib.metadata
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / '.tools'))
import numpy as np
from tokenizers import Tokenizer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SPLITS = ['train_fit', 'validation', 'test']
COLORS = ['#7aa2ff', '#43c6b0', '#f2b84b']
LABELS = ['negative', 'positive']
BR = re.compile(r'<br\s*/?>', re.I)
NEGATION = re.compile(r"\b(?:no|not|never|neither|nor|cannot)\b|\b\w+n['’]t\b", re.I)
CONTRAST = re.compile(r'\b(?:but|however|although|though|yet)\b', re.I)
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
TOKEN_FIELDS = ['raw_tokens', 'tokens', 'content_tokens',
                'unknown_tokens', 'negation_tail_256', 'contrast_tail_256']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                    allow_nan=False) + '\n', encoding='utf-8')


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        fields = list(rows[0]) if rows else ['none']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# Đọc dữ liệu local và đo tokenizer; không tải hoặc thay dataset.
def load_local(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['review', 'sentiment']:
            raise ValueError('Expected review,sentiment columns')
        records = list(reader)
    if len(records) != 50000:
        raise ValueError('Expected the complete 50000-row uploaded CSV')
    if any(r['sentiment'] not in ['negative', 'positive'] or not r['review'].strip() for r in records):
        raise ValueError('Unexpected/empty review or sentiment; do not silently skip rows')
    return records, dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path), columns=['review', 'sentiment'])


def clean(text):
    return ' '.join(BR.sub(' ', html.unescape(text)).split())


def load_token_measurements(path):
    """Reuse only deterministic token measurements for identical raw text."""
    with path.open(encoding='utf-8-sig', newline='') as f:
        cached = list(csv.DictReader(f))
    index = {}
    for r in cached:
        signature = tuple(r[k] for k in ['normalized_sha256', 'label', *TOKEN_FIELDS])
        previous = index.get(r['raw_sha256'])
        if previous and tuple(previous[k] for k in ['normalized_sha256', 'label', *TOKEN_FIELDS]) != signature:
            raise ValueError('Inconsistent token measurements for identical text')
        index[r['raw_sha256']] = r
    original = json.loads(path.with_name('eda_stats.json').read_text(encoding='utf-8'))['method']
    if not original['wordpiece_lengths_untruncated'] or original['special_tokens_included'] != 2:
        raise ValueError('Token cache does not contain full WordPiece measurements')
    return index, dict(mode='exact_text_sha256_cache', path=str(path), sha256=sha(path),
                       tokenizer_revision=original['source_revisions']['distilbert/distilbert-base-uncased'],
                       normalizer=original['normalizer'], scope='Only token counts/tail cue measurements reused; CSV labels, split and all aggregates recomputed')


def summary(values):
    a = np.asarray(values, dtype=float)
    return dict(zip(['min', 'q1', 'median', 'q3', 'max'], map(float, np.percentile(a, [0, 25, 50, 75, 100]))),
                mean=float(a.mean()), n=len(a))


def grouped_split(texts, labels, sizes):
    """Group the uploaded CSV by clean+casefold text, with exact class counts."""
    path = BASE / 'data/splits.npz'
    keys = np.array([digest(t.casefold()) for t in texts])
    groups = collections.defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            train = z['train_indices']
            val = z['val_indices']
            test = z['test_indices']
            if str(z['source_text_sha256']) != digest('\n'.join(keys)):
                raise ValueError('Saved split source differs')
    else:
        rng = np.random.default_rng(42)
        available = set(groups)

        def choose(count):
            remaining = np.array([count // 2, count // 2])
            selected = []
            for key in rng.permutation(sorted(available)):
                idx = groups[key]
                counts = np.bincount(labels[idx], minlength=2)
                if (counts <= remaining).all():
                    selected.extend(idx)
                    remaining -= counts
                    available.remove(key)
                if not remaining.any():
                    break
            if remaining.any():
                raise ValueError('Could not construct exact grouped stratified split')
            return rng.permutation(np.array(selected, dtype=np.int64))
        test = choose(sizes[2])
        val = choose(sizes[1])
        train = rng.permutation(np.setdiff1d(np.arange(len(labels)), np.r_[val, test]))
        np.savez_compressed(path, train_indices=train, val_indices=val, test_indices=test, seed=42,
                            source_text_sha256=digest('\n'.join(keys)), method='greedy_stratified_clean_casefold_groups')
    if not np.array_equal(np.sort(np.r_[train, val, test]), np.arange(len(labels))):
        raise ValueError('Split has overlap/missing indices')
    for indices, n in zip([train, val, test], sizes):
        if len(indices) != n or not np.array_equal(np.bincount(labels[indices], minlength=2), [n // 2, n // 2]):
            raise ValueError('Saved split counts differ from requested configuration')
    if any(set(keys[a]) & set(keys[b]) for a, b in [(train, val), (train, test), (val, test)]):
        raise ValueError('Normalized text groups cross splits')
    return train, val, test


def audit(tokenizer, records, sizes, token_cache=None):
    all_rows = []
    texts = []
    labels = []
    for split in ['csv']:
        raw = [r['review'] for r in records]
        ys = np.array([int(r['sentiment'] == 'positive') for r in records])
        if not np.array_equal(np.bincount(ys, minlength=2), [25000, 25000]):
            raise ValueError('Unexpected label counts')
        for start in range(0, len(raw), 256):
            batch = raw[start:start + 256]
            cleaned = [clean(t) for t in batch]
            raw_enc = tokenizer.encode_batch(batch) if tokenizer else [None] * len(batch)
            enc = tokenizer.encode_batch(cleaned) if tokenizer else [None] * len(batch)
            for j, (original, text, e0, e) in enumerate(zip(batch, cleaned, raw_enc, enc)):
                i = start + j
                neg = list(NEGATION.finditer(text))
                contrast = list(CONTRAST.finditer(text))
                if tokenizer:
                    ids = e.ids
                    content = len(ids) - 2
                    if not text or ids[0] != 101 or ids[-1] != 102:
                        raise ValueError(f'Invalid text/token framing: {split}:{i}')
                    cut = e.offsets[min(content, 254)][1] if content else 0
                    tokens = dict(raw_tokens=len(e0.ids), tokens=len(ids), content_tokens=content, unknown_tokens=ids.count(100),
                                  negation_tail_256=sum(m.end() > cut for m in neg), contrast_tail_256=sum(m.end() > cut for m in contrast))
                else:
                    measured = token_cache.get(digest(original))
                    if measured is None:
                        raise ValueError(
                            f'No exact-content token cache match for CSV row {i}; provide a local tokenizer')
                    expected = dict(label=int(ys[i]), raw_chars=len(original), clean_chars=len(text), words=len(text.split()),
                                    negation_cues=len(neg), contrast_cues=len(contrast))
                    if measured['normalized_sha256'] != digest(text.casefold()) or any(int(measured[k]) != v for k, v in expected.items()):
                        raise ValueError(
                            f'Cached measurement differs from live CSV content/label at row {i}')
                    tokens = {k: int(measured[k]) for k in TOKEN_FIELDS}
                    if tokens['content_tokens'] != tokens['tokens'] - 2:
                        raise ValueError('Invalid cached special-token count')
                row = dict(sample_id=f'{split}:{i:05d}', source_split=split, source_index=i, label=int(ys[i]),
                           raw_sha256=digest(original), normalized_sha256=digest(text.casefold()),
                           raw_chars=len(original), clean_chars=len(text), words=len(text.split()),
                           cleaned_changed=int(original != text),
                           **tokens, br_tags=len(BR.findall(original)),
                           entity_spans=len(re.findall(
                               r'&(?:#\d+|#x[\da-fA-F]+|[A-Za-z]+);', original)),
                           negation_cues=len(neg), contrast_cues=len(contrast))
                all_rows.append(row)
                texts.append(text)
                labels.append(int(ys[i]))
            if (start // 256) % 20 == 0:
                print(f'Audited local {split}: {min(start + 256, len(raw))}/{len(raw)}', flush=True)
    labels = np.array(labels)
    train, val, test = grouped_split(texts, labels, sizes)
    mapping = {int(i): name for name, indices in zip(SPLITS, [train, val, test]) for i in indices}
    for i, r in enumerate(all_rows):
        r['split'] = mapping[i]
    return all_rows, texts, labels, train, val


def statistics(rows, texts, labels, train, val):
    results = {}
    truncation = []
    padding = []
    duplicates = []
    for split in SPLITS:
        group = [r for r in rows if r['split'] == split]
        lengths = np.array([r['tokens'] for r in group])
        results[split] = dict(samples=len(group), labels=np.bincount([r['label'] for r in group], minlength=2).tolist(),
                              lengths={key: summary([r[key] for r in group]) for key in [
                                  'raw_chars', 'words', 'raw_tokens', 'tokens']},
                              br_reviews=sum(r['br_tags'] > 0 for r in group), entity_reviews=sum(r['entity_spans'] > 0 for r in group),
                              changed_by_cleanup=sum(r['cleaned_changed'] for r in group),
                              total_unknown_tokens=sum(r['unknown_tokens'] for r in group),
                              unknown_token_rate=sum(r['unknown_tokens'] for r in group) / \
                              sum(r['content_tokens'] for r in group),
                              mean_tokens_removed_by_cleanup=float(np.mean([r['raw_tokens'] - r['tokens'] for r in group])))
        for label in [0, 1]:
            subset = [r for r in group if r['label'] == label]
            n = np.array([r['tokens'] for r in subset])
            content = n - 2
            for limit in [128, 256, 512]:
                lost = np.maximum(n - limit, 0)
                truncation.append(dict(split=split, label=label, max_length=limit, samples=len(n),
                                       affected_reviews=int((lost > 0).sum()), affected_fraction=float((lost > 0).mean()),
                                       retained_content_token_fraction=float(
                                           np.minimum(content, limit - 2).sum() / content.sum()),
                                       median_lost_tokens_affected=float(np.median(lost[lost > 0])) if (lost > 0).any() else 0))
        for batch_size in [16, 32]:
            n = np.minimum(lengths, 256)
            if split == 'train_fit':
                n = np.random.default_rng(42).permutation(n)
            actual = int(n.sum())
            dynamic = sum(len(b) * int(b.max())
                          for b in [n[i:i + batch_size] for i in range(0, len(n), batch_size)])
            rounded = sum(len(b) * int(np.ceil(b.max() / 8) * 8)
                          for b in [n[i:i + batch_size] for i in range(0, len(n), batch_size)])
            fixed = len(n) * 256
            padding.append(dict(split=split, batch_size=batch_size, max_length=256, real_token_slots=actual,
                                fixed_slots=fixed, dynamic_slots=dynamic, dynamic_multiple8_slots=rounded,
                                fixed_padding_fraction=1 - actual / fixed, dynamic_padding_fraction=1 - actual / dynamic,
                                slot_reduction_vs_fixed=1 - rounded / fixed))
    integrity = {}
    for kind, key in [('raw', 'raw_sha256'), ('clean_casefold', 'normalized_sha256')]:
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        repeated = [g for g in groups.values() if len(g) > 1]
        cross = collections.Counter()
        for g in repeated:
            splits = sorted({r['split'] for r in g})
            for i, a in enumerate(splits):
                for b in splits[i + 1:]:
                    cross[a + ' / ' + b] += 1
            duplicates.append(dict(kind=kind, group_sha256=g[0][key], samples=len(g),
                                   labels=';'.join(map(str, sorted({r['label'] for r in g}))),
                                   splits=';'.join(splits), sample_ids=';'.join(r['sample_id'] for r in g)))
        integrity[kind] = dict(unique_texts=len(groups), duplicate_groups=len(repeated),
                               duplicate_extra_rows=len(rows) - len(groups), conflicting_label_groups=sum(len({r['label'] for r in g}) > 1 for g in repeated),
                               cross_split_groups=dict(cross))
    # Document frequencies preserve negation bigrams; no classifier or stopword deletion from model input.
    counts = [collections.Counter(), collections.Counter()]
    for i in train:
        words = WORD.findall(texts[i].lower())
        terms = set(words) | {a + ' ' + b for a, b in zip(words, words[1:])}
        counts[labels[i]].update(terms)
    lexical = []
    for term in counts[0].keys() | counts[1].keys():
        a, b = counts[0][term], counts[1][term]
        if min(a, b) < 25 or a + b < 100:
            continue
        per_class = len(train) // 2
        score = float(np.log((b + .5) / (per_class - b + .5)) - \
                      np.log((a + .5) / (per_class - a + .5)))
        lexical.append(dict(term=term, negative_document_frequency=a,
                       positive_document_frequency=b, positive_log_odds=score))
    lexical.sort(key=lambda r: (r['positive_log_odds'], r['term']))
    cues = {s: dict(samples=sum(r['split'] == s for r in rows),
                    reviews_with_negation=sum(
                        r['split'] == s and r['negation_cues'] > 0 for r in rows),
                    reviews_with_negation_in_truncated_tail_256=sum(
                        r['split'] == s and r['negation_tail_256'] > 0 for r in rows),
                    reviews_with_contrast=sum(
                        r['split'] == s and r['contrast_cues'] > 0 for r in rows),
                    reviews_with_contrast_in_truncated_tail_256=sum(r['split'] == s and r['contrast_tail_256'] > 0 for r in rows)) for s in SPLITS}
    return dict(splits=results, integrity=integrity, cues=cues, truncation=truncation, padding=padding,
                empty_clean_reviews=sum(not t for t in texts), lexical=lexical[:12] + lexical[-12:]), duplicates



def positive_matches(text, terms):
    """Offsets on original cleaned text; phrases use the same word sequence as lexical EDA."""
    words = list(re.finditer(WORD.pattern, text, re.I))
    spans = []
    for i, word in enumerate(words):
        term = word.group().lower()
        if term in terms:
            spans.append((term, word.start(), word.end()))
        if i + 1 < len(words):
            pair = term + ' ' + words[i + 1].group().lower()
            if pair in terms:
                spans.append((pair, word.start(), words[i + 1].end()))
    return spans


def positive_truncation(records, source, tokenizer_path, out):
    """Train-only cue loss at exact WordPiece boundaries; no model inference."""
    stats = json.loads((out / 'eda_stats.json').read_text(encoding='utf-8'))
    split_path = BASE / 'data/splits.npz'
    if source['sha256'] != stats['method']['source']['sha256'] or sha(split_path) != stats['method']['split_sha256']:
        raise ValueError('CSV/split differs from the existing EDA')
    with np.load(split_path, allow_pickle=False) as saved:
        train = np.sort(saved['train_indices'])
    terms = {r['term'] for r in stats['lexical'][-12:]}
    if len(terms) != 12 or any(r['positive_log_odds'] <= 0 for r in stats['lexical'][-12:]):
        raise ValueError('Expected the 12 positive-associated cues already selected by train EDA')
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    with (out / 'eda_records.csv').open(encoding='utf-8-sig', newline='') as f:
        previous = {int(r['source_index']): r for r in csv.DictReader(f)}
    occurrence = collections.Counter()
    frequencies = [collections.Counter(), collections.Counter()]
    rows, examples = [], []
    for start in range(0, len(train), 256):
        indices = train[start:start + 256]
        texts = [clean(records[i]['review']) for i in indices]
        encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
        for i, text, encoding in zip(indices, texts, encoded):
            label = int(records[i]['sentiment'] == 'positive')
            cache = previous[int(i)]
            if digest(records[i]['review']) != cache['raw_sha256'] or len(encoding.ids) != int(cache['content_tokens']):
                raise ValueError(f'WordPiece counts/text differ from EDA row {i}')
            spans = positive_matches(text, terms)
            frequencies[label].update({term for term, _, _ in spans})
            row = dict(source_index=int(i), label=label, content_tokens=len(encoding.ids), full_cues=len(spans))
            for term, _, _ in spans:
                occurrence[(label, term, 'full')] += 1
            for limit in (128, 256, 512):
                cap = limit - 2
                cut = encoding.offsets[min(cap, len(encoding.ids)) - 1][1] if encoding.ids else 0
                kept = [(term, begin, end) for term, begin, end in spans if end <= cut]
                row[f'kept_{limit}'] = len(kept)
                row[f'lost_{limit}'] = len(spans) - len(kept)
                for term, _, _ in kept:
                    occurrence[(label, term, limit)] += 1
                if limit == 256 and spans and not kept and label == 1 and len(examples) < 4:
                    term, begin, end = spans[0]
                    examples.append(dict(source_index=int(i), label=label, cue=term,
                        kept_end=text[max(0, cut-110):cut], lost_cue_context=text[max(cut, begin-55):min(len(text), end+65)],
                        boundary_character=cut, cue_begin=begin, cue_end=end))
            assert row['kept_128'] <= row['kept_256'] <= row['kept_512'] <= row['full_cues']
            rows.append(row)
        if start % 4096 == 0:
            print(f'Positive-cue audit: {min(start+256, len(train))}/{len(train)} train reviews', flush=True)
    if len(rows) != 40000 or sum(r['label'] for r in rows) != 20000:
        raise ValueError('Expected 40k train reviews, balanced 20k/20k')
    summaries = []
    for label in (0, 1):
        subset = [r for r in rows if r['label'] == label]
        full = sum(r['full_cues'] for r in subset)
        with_cue = sum(r['full_cues'] > 0 for r in subset)
        for limit in (128, 256, 512):
            kept = sum(r[f'kept_{limit}'] for r in subset)
            lost_any = sum(r[f'lost_{limit}'] > 0 for r in subset)
            lost_all = sum(r['full_cues'] > 0 and r[f'kept_{limit}'] == 0 for r in subset)
            summaries.append(dict(label=LABELS[label], max_length=limit, samples=len(subset),
                reviews_with_cues=with_cue, total_cues=full, kept_cues=kept, lost_cues=full-kept,
                lost_cue_fraction=(full-kept)/full, reviews_lost_any=lost_any, reviews_lost_all=lost_all,
                lost_any_fraction_with_cues=lost_any/with_cue, lost_all_fraction_with_cues=lost_all/with_cue))
    term_rows = []
    for old in stats['lexical'][-12:]:
        term = old['term']
        if frequencies[0][term] != old['negative_document_frequency'] or frequencies[1][term] != old['positive_document_frequency']:
            raise ValueError('Cue extraction differs from train lexical EDA')
        row = dict(old, positive_occurrences=occurrence[(1, term, 'full')])
        for limit in (128, 256, 512):
            row[f'positive_lost_{limit}'] = occurrence[(1, term, 'full')] - occurrence[(1, term, limit)]
        term_rows.append(row)
    audit = dict(created_utc=datetime.now(timezone.utc).isoformat(), split='train_fit',
        source_sha256=source['sha256'], split_sha256=sha(split_path), tokenizer_path=str(tokenizer_path),
        tokenizer_sha256=sha(tokenizer_path), script_sha256=sha(__file__), terms=term_rows, summary=summaries,
        method=dict(selection='12 highest positive document log-odds terms from existing train EDA',
            support='total DF>=100 and each class DF>=25; +0.5 smoothing; 20k reviews per class',
            matching='same WORD unigrams/bigrams as EDA; original-character offsets',
            unit='cue occurrences, not WordPiece tokens; overlapping different phrases counted separately',
            boundary='right truncation; max_length includes CLS/SEP; cue lost if end extends beyond retained content',
            denominator='cue loss / all full-text cue occurrences; review loss / reviews containing at least one cue',
            inference=False, semantic_importance=False))
    save_csv(out / 'positive_truncation_records.csv', rows)
    save_csv(out / 'positive_truncation_summary.csv', summaries)
    save_csv(out / 'positive_truncation_terms.csv', term_rows)
    save_csv(out / 'positive_truncation_examples.csv', examples)
    save_json(out / 'positive_truncation.json', audit)
    positive = [r for r in summaries if r['label'] == 'positive']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    x = np.arange(3)
    kept = [100*r['kept_cues']/r['total_cues'] for r in positive]
    axes[0].bar(x, kept, color='#43c6b0', label='Giữ lại')
    axes[0].bar(x, [100-v for v in kept], bottom=kept, color='#ed8580', label='Bị mất / không còn đủ cụm')
    axes[0].set(title='Lượt cue trong 20.000 review positive', ylabel='% tổng lượt cue trước cắt', ylim=(0, 108))
    axes[0].legend(fontsize=9)
    for i, row in enumerate(positive):
        axes[0].text(i, kept[i]/2, f'{kept[i]:.1f}%', ha='center', va='center')
        axes[0].text(i, kept[i]+(100-kept[i])/2, f"{100-kept[i]:.1f}%", ha='center', va='center')
    axes[1].bar(x-.18, [100*r['lost_any_fraction_with_cues'] for r in positive], width=.36, color='#7aa2ff', label='Mất ít nhất 1 cue')
    axes[1].bar(x+.18, [100*r['lost_all_fraction_with_cues'] for r in positive], width=.36, color='#f2b84b', label='Mất hết cue khảo sát')
    axes[1].set(title=f"Chỉ xét {positive[0]['reviews_with_cues']:,} positive review có cue", ylabel='% review có cue trước cắt', ylim=(0, 100))
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.set_xticks(x, ['128', '256', '512'])
        ax.set_xlabel('max_length, gồm 2 token đặc biệt')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Train fit · mất tín hiệu từ vựng positive khi cắt phải', fontweight='bold')
    fig.savefig(out / 'figures/eda_08_positive_truncation.png', dpi=160)
    plt.close(fig)
    (out / 'eda_report.html').write_text(report(stats, stats['figures'], out), encoding='utf-8')
    print(json.dumps(dict(positive_cue_audit=str(out/'positive_truncation.json'), rows=len(rows))), flush=True)


def figures(rows, stats, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'figure.facecolor': '#141f36', 'axes.facecolor': '#141f36',
                         'text.color': '#e8ecf6', 'axes.labelcolor': '#e8ecf6', 'xtick.color': '#aebdd3', 'ytick.color': '#aebdd3',
                         'axes.edgecolor': '#708099', 'savefig.facecolor': '#141f36', 'legend.labelcolor': '#e8ecf6'})
    result = []

    def save(fig, name, caption):
        fig.tight_layout()
        fig.savefig(out / name, dpi=200, bbox_inches='tight')
        plt.close(fig)
        result.append(dict(file=name, caption=caption))
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(3)
    for label, color in zip([0, 1], ['#ed8580', '#43c6b0']):
        bars = ax.bar(x + (label - .5) * .32, [stats['splits'][s]['labels'][label]
                      for s in SPLITS], width=.32, color=color, label=LABELS[label])
        ax.bar_label(bars, padding=3)
    ax.set(xticks=x, xticklabels=SPLITS, ylabel='Reviews', title='Sentiment labels by saved split')
    ax.legend()
    ax.margins(y=.2)
    save(fig, 'eda_01_labels.png',
         'Số review và nhãn theo split; cân bằng theo số lượng không chứng minh không có trùng văn bản.')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(axes, ['raw_chars', 'words', 'tokens'], ['Raw characters', 'Whitespace words', 'WordPiece tokens incl. CLS/SEP']):
        parts = ax.boxplot([[r[key] for r in rows if r['split'] == s] for s in SPLITS],
                           tick_labels=SPLITS, showfliers=False, patch_artist=True, medianprops={'color': 'white'})
        for patch, color in zip(parts['boxes'], COLORS):
            patch.set_facecolor(color)
        ax.set(title=title, ylabel='Count')
        ax.grid(axis='y', alpha=.15)
    save(fig, 'eda_02_lengths.png',
         'Boxplot Q1, trung vị, Q3; whisker 1.5 IQR, ẩn dấu ngoại lai để đọc được phần trung tâm. Không loại review; min/max có trong JSON.')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for label, color in zip([0, 1], ['#ed8580', '#43c6b0']):
        a = np.array([r['tokens'] for r in rows if r['split']
                     == 'train_fit' and r['label'] == label])
        axes[0].hist(a, bins=np.geomspace(8, max(r['tokens'] for r in rows) + 1, 60),
                     density=True, histtype='step', color=color, label=LABELS[label])
        a = np.sort(a)
        axes[1].plot(a, np.arange(1, len(a) + 1) / len(a), color=color, label=LABELS[label])
    for ax in axes:
        for limit in [128, 256, 512]:
            ax.axvline(limit, color='#aebdd3', ls='--', alpha=.5)
        ax.set_xscale('log')
        ax.set_xlabel('Original untruncated WordPiece length')
        ax.legend()
    axes[0].set(title='Train-fit lengths by sentiment', ylabel='Density')
    axes[1].set(title='Empirical cumulative distribution', ylabel='Fraction of reviews')
    save(fig, 'eda_03_token_coverage.png',
         'Độ dài tokenize đầy đủ, chưa truncation/padding; ba vạch 128/256/512 giúp xem giới hạn nội dung thật sự, không suy số token từ số từ.')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for label, color in zip([0, 1], ['#ed8580', '#43c6b0']):
        items = [r for r in stats['truncation'] if r['split']
                 == 'train_fit' and r['label'] == label]
        axes[0].plot([r['max_length'] for r in items], [100 * r['affected_fraction']
                     for r in items], marker='o', color=color, label=LABELS[label])
        axes[1].plot([r['max_length'] for r in items], [100 * r['retained_content_token_fraction']
                     for r in items], marker='o', color=color, label=LABELS[label])
    for ax in axes:
        ax.set(xticks=[128, 256, 512], xlabel='max_length incl. 2 special tokens')
        ax.legend()
        ax.grid(alpha=.15)
    axes[0].set(title='Train-fit reviews losing a suffix', ylabel='Affected reviews (%)')
    axes[1].set(title='Corpus content tokens retained', ylabel='Retained tokens (%)')
    save(fig, 'eda_04_truncation.png',
         'Phân biệt tỷ lệ review bị cắt với tỷ lệ token còn giữ. Mất token không đồng nghĩa mất nhãn; không dùng số liệu Test để chọn max_length.')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    group = [r for r in stats['padding'] if r['split'] == 'train_fit']
    for i, key in enumerate(['fixed_padding_fraction', 'dynamic_padding_fraction']):
        axes[0].bar(np.arange(2) + (i - .5) * .3, [100 * r[key] for r in group],
                    width=.3, color=COLORS[i], label=['Fixed 256', 'Dynamic longest'][i])
    axes[0].set(xticks=[0, 1], xticklabels=['batch 16', 'batch 32'],
                ylabel='Padding slots (%)', title='Train-fit padding simulation')
    axes[0].legend()
    for split, color in zip(SPLITS, COLORS):
        a = np.array([r['raw_tokens'] - r['tokens'] for r in rows if r['split'] == split])
        axes[1].hist(a, bins=40, histtype='step', label=split, color=color)
    axes[1].set(title='Token change after HTML/whitespace cleanup',
                xlabel='Raw tokens minus cleaned tokens', ylabel='Reviews')
    axes[1].legend()
    save(fig, 'eda_05_padding_cleanup.png', 'Padding mô phỏng theo thứ tự dòng CSV trong từng tập, Train shuffle seed 42, cap 256; không đo tốc độ hay VRAM. Làm sạch chỉ đổi br, HTML entity và whitespace, không xóa phủ định/dấu câu.')
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(3)
    for j, (key, label) in enumerate([('reviews_with_negation', 'Negation anywhere'), ('reviews_with_negation_in_truncated_tail_256', 'Negation removed by 256'), ('reviews_with_contrast_in_truncated_tail_256', 'Contrast cue removed by 256')]):
        ax.bar(x + (j - 1) * .25, [100 * stats['cues'][s][key] / stats['cues'][s]
               ['samples'] for s in SPLITS], width=.25, color=COLORS[j], label=label)
    ax.set(xticks=x, xticklabels=SPLITS, ylabel='Reviews (%)',
           title='Lexical cue audit around truncation')
    ax.legend(fontsize=8)
    save(fig, 'eda_06_negation_tail.png', 'Regex nhận diện no/not/never/neither/nor/cannot và dạng n’t; contrast gồm but/however/although/though/yet. Chỉ là cue từ vựng, không phải phân tích ngữ nghĩa hay chứng minh suffix chứa nhãn đúng.')
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, items, title, color in zip(axes, [stats['lexical'][:12], stats['lexical'][-12:]], ['More frequent in negative train reviews', 'More frequent in positive train reviews'], ['#ed8580', '#43c6b0']):
        ax.barh([r['term'] for r in items], [r['positive_log_odds'] for r in items], color=color)
        ax.set(title=title, xlabel='Smoothed positive-vs-negative document log-odds')
    save(fig, 'eda_07_lexical_cues.png', 'Document frequency unigram/bigram chỉ trên Train fit; xét term tổng DF ≥100 và mỗi lớp ≥25. Không dùng từ top làm quy tắc gán nhãn; log-odds không phải trọng số Transformer.')
    return result


def report(stats, plots, out):
    esc = lambda v: html.escape(str(v))

    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + esc(h) + '</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + esc(c) + '</td>' for c in r) + '</tr>' for r in rows) + '</tbody></table></div>'

    def image(i):
        p = plots[i]
        data = base64.b64encode((out / 'figures' / p['file']).read_bytes()).decode()
        return '<figure><img src="data:image/png;base64,' + data + '" alt="' + esc(p['caption']) + '"><figcaption>' + esc(p['caption']) + '</figcaption></figure>'
    sections = []
    def section(key, title, body):
        sections.append((key, title, body))
    section('scope', '01 · Bài toán và split', '<p>Phân tích cảm xúc nhị phân trên đúng file IMDB_Film_Dataset.csv người dùng cung cấp. Đã audit đủ 50.000 dòng dữ liệu. CSV không có split gốc; train/validation/test là phép chia nội bộ đã lưu, không được gọi là official test IMDB. Nhóm clean+casefold trùng văn bản được giữ cùng tập; chưa có movie_id để kiểm tra độc lập theo phim.</p>' + \
            table(['Tập', 'Review', 'Negative', 'Positive'], [[s, v['samples'], *v['labels']] for s, v in stats['splits'].items()]) + image(0))
    token_note = 'Số đo WordPiece tái sử dụng từ cache chỉ khi SHA-256 văn bản gốc, nhãn, nội dung sau làm sạch và các cue khớp chính xác từng dòng CSV; không tải dataset/tokenizer. Mọi phép chia tập và thống kê đều tính lại từ CSV.' if stats[
        'method']['token_measurement_source']['mode'] == 'exact_text_sha256_cache' else 'WordPiece tính trực tiếp bằng tokenizer local, không truncation hoặc padding trước khi đo.'
    section('length', '02 · Độ dài thật và WordPiece', '<p>' + esc(token_note) + '</p>' + image(1) + image(2) + table(['Tập', 'Đo độ dài', 'Q1', 'Trung vị', 'Q3', 'Max'], [
            [s, k, *[f'{v["lengths"][k][q]:.1f}' for q in ['q1', 'median', 'q3', 'max']]] for s, v in stats['splits'].items() for k in ['words', 'raw_tokens', 'tokens']]))
    section('truncation', '03 · Nội dung mất khi truncation', image(3) + table(['Tập', 'Nhãn', 'max_length', 'Review bị cắt (%)', 'Token nội dung giữ (%)'], [[r['split'], LABELS[r['label']], r['max_length'], f'{100 * r["affected_fraction"]:.2f}', f'{100 * r["retained_content_token_fraction"]:.2f}'] for r in stats[
            'truncation']]) + '<p>max_length gồm [CLS]/[SEP]; 256 chỉ giữ tối đa 254 token nội dung. Chưa chạy model nên chưa biết ảnh hưởng tới accuracy/F1. Baseline 256 giữ theo đặc tả; chỉ dùng train/validation để quyết định thử 512.</p>')
    section('cleanup', '04 · Làm sạch và padding', image(4) + table(['Tập', 'Có br', 'Có entity', 'Mean token giảm', 'UNK (%)'], [[s, v['br_reviews'], v['entity_reviews'], f'{v["mean_tokens_removed_by_cleanup"]:.2f}', f'{100 * v["unknown_token_rate"]:.5f}'] for s, v in stats['splits'].items()]) + table(
        ['Tập', 'Batch', 'Fixed padding (%)', 'Dynamic padding (%)', 'Giảm slots với dynamic/8 (%)'], [[r['split'], r['batch_size'], f'{100 * r["fixed_padding_fraction"]:.2f}', f'{100 * r["dynamic_padding_fraction"]:.2f}', f'{100 * r["slot_reduction_vs_fixed"]:.2f}'] for r in stats['padding']]))
    section('cues', '05 · Phủ định, tương phản và từ vựng', image(5) + image(6) + \
            '<p>Không xóa stopword, phủ định, dấu câu, không đảo/thay từ tự động hoặc dịch vòng để augmentation khi chưa xác minh giữ nhãn. Review có thể trộn nhận xét tốt/xấu, mỉa mai hoặc kết luận ở cuối; cue từ vựng chưa đo được các hiện tượng đó.</p>')
    positive_path = out / 'positive_truncation.json'
    if positive_path.is_file():
        positive = json.loads(positive_path.read_text(encoding='utf-8'))
        if positive['source_sha256'] != stats['method']['source']['sha256'] or positive['split_sha256'] != stats['method']['split_sha256']:
            raise ValueError('Positive-cue audit belongs to a different dataset/split')
        picture = base64.b64encode((out / 'figures/eda_08_positive_truncation.png').read_bytes()).decode()
        body = '<p>Chỉ 40.000 review Train fit; dùng 12 unigram/bigram có log-odds dương cao nhất trong EDA từ vựng: ' + esc(', '.join(r['term'] for r in positive['terms'])) + '.</p>'
        body += '<p>max_length gồm CLS/SEP, nên 256 giữ tối đa 254 WordPiece nội dung. Đếm lượt từ/cụm không còn đầy đủ sau cắt; các cụm khác nhau chồng lấn được đếm riêng. Đây là tín hiệu liên hệ với nhãn, không phải từ quyết định nhãn hoặc importance của model.</p>'
        body += '<figure><img alt="Cue positive bị mất khi truncation" src="data:image/png;base64,' + picture + '"><figcaption>Trái: mẫu số là tổng lượt cue trước cắt trong positive review. Phải: mẫu số chỉ là positive review có ít nhất một cue trước cắt.</figcaption></figure>'
        body += table(['Nhãn thật', 'max_length', 'Review có cue', 'Lượt trước cắt', 'Giữ', 'Mất', 'Mất lượt (%)', 'Review mất ≥1', 'Review mất hết'], [[r['label'], r['max_length'], r['reviews_with_cues'], r['total_cues'], r['kept_cues'], r['lost_cues'], f"{100*r['lost_cue_fraction']:.2f}", r['reviews_lost_any'], r['reviews_lost_all']] for r in positive['summary']])
        body += table(['Cue', 'DF positive', 'DF negative', 'Lượt trong positive', 'Mất ở 256', 'Mất ở 512'], [[r['term'], r['positive_document_frequency'], r['negative_document_frequency'], r['positive_occurrences'], r['positive_lost_256'], r['positive_lost_512']] for r in positive['terms']])
        body += '<p>Review mất hết 12 cue khảo sát vẫn có thể còn tín hiệu sentiment khác. Các cue cũng xuất hiện trong review negative, có thể đi với phủ định, tương phản hoặc mỉa mai. Không suy ra mức giảm accuracy/F1 chỉ từ số cue bị mất. So sánh 256/512 bằng validation; không đổi augmentation hoặc xóa stopword từ phép đếm này.</p>'
        body += '<p>Artifact: <a href="positive_truncation_summary.csv">tổng hợp</a> · <a href="positive_truncation_terms.csv">từng cue</a> · <a href="positive_truncation_records.csv">từng review</a> · <a href="positive_truncation_examples.csv">ví dụ mất cue</a> · <a href="positive_truncation.json">phương pháp và hash</a>.</p>'
        section('positive-cues', '05b · Tín hiệu positive mất khi cắt token', body)
    section('duplicates', '06 · Văn bản trùng và rò rỉ', table(['Phạm vi', 'Nhóm trùng', 'Hàng dư do trùng', 'Nhóm khác nhãn', 'Nhóm đi qua split'], [[k, v['duplicate_groups'], v['duplicate_extra_rows'], v['conflicting_label_groups'], json.dumps(v['cross_split_groups'])] for k, v in stats['integrity'].items(
    )]) + '<p>Raw: SHA-256 review gốc trong CSV. Clean+casefold: giải mã entity, bỏ br, gộp whitespace và casefold; không bỏ dấu câu. Giữ mọi dòng, không sửa nhãn; chỉ giữ các bản trùng cùng tập khi chia dữ liệu. Chưa kiểm tra near-duplicate hoặc cùng phim. Chi tiết trong duplicate_groups.csv.</p>')
    section('decisions', '07 · Kết luận dùng cho đặc tả', table(['Quan sát', 'Hướng xử lý', 'Giới hạn'], [
        ['Lớp cân bằng', 'Không cần class weighting/oversampling theo số lượng', 'Chưa suy ra độ khó hai lớp'],
        ['Độ dài WordPiece khác số từ', 'Đếm token thật, baseline cap 256, đo riêng 128/256/512',
            'Không chọn max_length bằng Test'],
        ['Có HTML/whitespace', 'Chỉ chuẩn hóa br/entity/whitespace, giữ text gốc',
            'Không tự xóa nội dung dấu câu/negation'],
        ['Padding ở cap 256', 'Dynamic longest giảm không đáng kể; dynamic làm tròn 8 không giảm slots train/val; baseline fixed padding 256',
            'Đo lại nếu đổi cap, batch hoặc cách nhóm độ dài; chưa đo speedup/VRAM'],
        ['Cue xuất hiện ở suffix bị cắt', 'Giữ negation; theo dõi lỗi validation ở review dài',
            'Regex không thay thế nhãn sentiment'],
        ['Trùng văn bản', 'Giữ nhóm duplicate cùng tập trong phép chia CSV',
            'Không khẳng định dữ liệu sạch near-duplicate hoặc độc lập theo phim'],
        ['Pretrained base DistilBERT', 'Tokenizer dùng cho EDA; chưa có inference sentiment',
            'Base weights chưa có head sentiment đã fine-tune']
    ]) + '<p>Nguồn: <a href="https://huggingface.co/datasets/stanfordnlp/imdb">IMDB dataset card</a>, <a href="https://huggingface.co/distilbert/distilbert-base-uncased">DistilBERT model card</a>, <a href="https://huggingface.co/docs/transformers/main/en/pad_truncation">padding/truncation</a>. Liên kết chỉ để tham khảo, không cần mạng khi xem biểu đồ.</p>')
    section('method', '08 · Tái lập và artifact', '<p>Chưa train model hoặc chạy test inference. Toàn bộ số liệu là audit dữ liệu/tokenizer; Test chỉ mô tả.</p><pre>' + \
            esc(json.dumps(stats['method'], ensure_ascii=False, indent=2)) + '</pre>')
    nav = ''.join('<a href="#' + key + '">' + esc(title) + '</a>' for key, title, _ in sections)
    body = ''.join('<section id="' + key + '"><h2>' + esc(title) + '</h2>' + \
                   content + '</section>' for key, title, content in sections)
    css = '''*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e8ecf6;font:15px/1.65 "Segoe UI",Arial,sans-serif}a{color:#8bc4ff}.shell{display:grid;grid-template-columns:230px minmax(0,1fr)}nav{position:sticky;top:0;height:100vh;padding:25px 18px;background:#10192b;overflow:auto}nav a{display:block;padding:9px 0;text-decoration:none;font-size:13px}main{min-width:0;padding:30px clamp(18px,4vw,50px)}h1{font-size:32px}h2{font-size:23px}section{border-top:1px dashed #33435f;margin-top:35px;padding-top:20px;scroll-margin-top:20px}p,figcaption{color:#bbc9de;overflow-wrap:anywhere}.scroll{overflow:auto;border:1px solid #33435f;border-radius:8px;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px;text-align:left;border-bottom:1px solid #33435f;white-space:nowrap}th{background:#1a2841;cursor:pointer}figure{margin:24px 0;background:#141f36;padding:12px;border-radius:8px}figure img{width:100%;cursor:zoom-in}figcaption{font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}dialog{border:0;background:transparent;max-width:96vw;max-height:96vh}dialog img{max-width:94vw;max-height:93vh}dialog::backdrop{background:#000d}@media(max-width:900px){.shell{display:block}nav{position:relative;height:auto;display:flex;gap:20px;padding:12px}nav a{white-space:nowrap}h1{font-size:26px}}'''
    js = '''const d=document.querySelector('dialog');document.querySelectorAll('figure img').forEach(i=>i.onclick=()=>{d.querySelector('img').src=i.src;d.showModal()});d.onclick=()=>d.close();document.querySelectorAll('th').forEach((h,i)=>{h.tabIndex=0;const t=h.closest('table'),col=[...h.parentNode.children].indexOf(h);function sort(){h.dataset.asc=h.dataset.asc==='1'?'0':'1';const s=h.dataset.asc==='1'?1:-1;[...t.tBodies[0].rows].sort((a,b)=>{let x=a.cells[col].textContent,y=b.cells[col].textContent;return s*(isNaN(+x)||isNaN(+y)?x.localeCompare(y):x-y)}).forEach(r=>t.tBodies[0].appendChild(r))}h.onclick=sort;h.onkeydown=e=>{if(e.key==='Enter'){sort()}}});'''
    return '<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LAB3 · IMDB sentiment EDA</title><style>' + css + '</style><div class="shell"><nav>' + nav + '</nav><main><h1>EDA IMDB · Sentiment và tokenization</h1><p>' + esc(stats['created_utc']) + ' · thời gian UTC · audit 50.000 review, không phải metrics mô hình</p>' + body + '</main></div><dialog><img alt="Biểu đồ phóng to"></dialog><script>' + js + '</script></html>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=BASE / 'data/IMDB_Film_Dataset.csv')
    parser.add_argument('--positive-cues-only', action='store_true', help='Add train-only positive-cue truncation audit to existing EDA')
    parser.add_argument('--tokenizer', type=Path, default=BASE / 'data/tokenizer/tokenizer.json')
    parser.add_argument('--token-cache', type=Path, default=BASE / 'archives/eda_hub_superseded_20261117/eda_records.csv',
                        help='Optional full-token audit cache; accepted only for exact text hash, cleanup and label matches')
    parser.add_argument('--split-sizes', type=int, nargs=3,
                        default=[40000, 5000, 5000], metavar=('TRAIN', 'VAL', 'TEST'))
    args = parser.parse_args()
    if sum(args.split_sizes) != 50000 or any(n <= 0 or n % 2 for n in args.split_sizes):
        parser.error('Split sizes must be positive even counts totaling 50000')
    started = time.perf_counter()
    records, source = load_local(args.csv.resolve())
    out = BASE / 'reports'
    out.mkdir(exist_ok=True)
    if args.positive_cues_only:
        tokenizer_path = args.tokenizer
        if not tokenizer_path.is_file():
            assets = BASE / 'data/pretrained'
            manifest = json.loads((assets / 'manifest.json').read_text(encoding='utf-8'))['base']
            tokenizer_path = assets / manifest['path'] / 'tokenizer.json'
            key = str(tokenizer_path.relative_to(assets))
            if sha(tokenizer_path) != manifest['hashes'][key]:
                raise ValueError('Local pretrained tokenizer hash differs')
        positive_truncation(records, source, tokenizer_path, out)
        return
    tokenizer = None
    cache = None
    if args.tokenizer.is_file():
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        token_source = dict(mode='local_tokenizer', path=str(args.tokenizer), sha256=sha(
            args.tokenizer), normalizer=json.loads(tokenizer.to_str())['normalizer'])
    elif args.token_cache.is_file():
        cache, token_source = load_token_measurements(args.token_cache)
    else:
        raise FileNotFoundError(
            'Local tokenizer or exact-content token measurements required; no downloads performed.')
    rows, texts, labels, train, val = audit(tokenizer, records, args.split_sizes, cache)
    token_source.update(matched_csv_rows=len(rows), unmatched_csv_rows=0)
    stats, duplicates = statistics(rows, texts, labels, train, val)
    plots = figures(rows, stats, out / 'figures')
    stats.update(created_utc=datetime.now(timezone.utc).isoformat(), figures=plots,
                 method=dict(dataset='User-provided IMDB_Film_Dataset.csv', source=source, raw_source_verified=True,
                             tokenizer='distilbert-base-uncased', token_measurement_source=token_source,
                             special_tokens_included=2, wordpiece_lengths_untruncated=True,
                             cleaning='html.unescape once, replace <br> with spaces, collapse whitespace; no stopword/punctuation/negation removal',
                             split='greedy stratified clean+casefold groups on uploaded CSV; seed 42; no official split metadata',
                             split_sizes=args.split_sizes, official_test_split=False,
                             split_sha256=sha(BASE / 'data/splits.npz'), script_sha256=sha(__file__),
                             versions={name: importlib.metadata.version(
                                 name) for name in ['numpy', 'matplotlib', 'tokenizers']},
                             models_trained=False, test_inference_run=False, elapsed_seconds=time.perf_counter() - started))
    if sha(args.csv.resolve()) != source['sha256']:
        raise RuntimeError('Input CSV changed during EDA')
    save_csv(out / 'eda_records.csv', rows)
    save_csv(out / 'duplicate_groups.csv', duplicates)
    save_csv(out / 'truncation.csv', stats['truncation'])
    save_csv(out / 'padding.csv', stats['padding'])
    save_json(out / 'eda_stats.json', stats)
    (out / 'eda_report.html').write_text(report(stats, plots, out), encoding='utf-8')
    print(json.dumps(dict(samples=len(rows), splits={
          s: r['samples'] for s, r in stats['splits'].items()}, report=str(out / 'eda_report.html'))), flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    main()
