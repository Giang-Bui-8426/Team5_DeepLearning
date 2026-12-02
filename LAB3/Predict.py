"""Two test tasks and one offline HTML report; no training or model selection from test."""
import argparse
import base64
import csv
import gc
import json
import re
import time
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import Corpus, WordPieceDataset, classification_loader, clean, fastai_tokens
from metrics import (BASE, CLASSES, RUNS, classification, device_for, file_hash, read_json, save_csv,
                     save_json, sync, versions)
from model import asset, hf_classifier, hf_tokenizer, ulm_classifier
from TrainReport import document, table

REPORT_DIR = BASE / 'reports'
SELECTION_PATH = REPORT_DIR / 'selection.json'
BATCH_SIZE = 32
NUM_WORKERS = 0
SEED = 42
BAI1_MAX_LENGTH = 256
TASKS = ['bai1_pretrained', 'bai2_best']
MAX_EXAMPLES = 4
NEGATION = re.compile(r"\b(?:no|not|never|neither|nor|cannot)\b|\b\w+n['’]t\b", re.I)
CONTRAST = re.compile(r'\b(?:but|however|although|though|yet)\b', re.I)


def prediction_rows(folder):
    with (Path(folder) / 'test_predictions.csv').open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def validate_bundle(folder):
    info = read_json(folder / 'test_metrics.json')
    if info['status'] != 'completed':
        return info
    for name, digest in info['artifact_hashes'].items():
        if file_hash(folder / name) != digest:
            raise ValueError(f'Artifact mismatch: {folder / name}')
    rows = prediction_rows(folder)
    if len(rows) != 5000 or len({r['source_index'] for r in rows}) != 5000:
        raise ValueError('Incomplete or repeated test indices')
    y = np.array([int(r['true_label']) for r in rows])
    p = np.array([[float(r['p_negative']), float(r['p_positive'])] for r in rows])
    result = classification(y, p)
    if not np.array_equal(np.bincount(y, minlength=2), [2500, 2500]):
        raise ValueError('Test label support differs')
    for k in ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']:
        if not np.isclose(result[k], info['metrics'][k], atol=1e-10, rtol=0):
            raise ValueError(f'Stored metric differs: {k}')
    if result['confusion_matrix'] != info['metrics']['confusion_matrix']:
        raise ValueError('Confusion matrix differs')
    for i, r in enumerate(rows):
        if int(r['test_position']) != i or int(r['predicted_label']) != int(p[i].argmax()) or bool(int(r['correct'])) != bool(y[i] == p[i].argmax()):
            raise ValueError('Prediction row differs from probabilities/order')
        if not np.isclose(float(r['confidence']), p[i].max()):
            raise ValueError('Confidence differs')
    if info.get('schema_version', 1) >= 2:
        logits = np.array([[float(row['logit_negative']), float(row['logit_positive'])]
                           for row in rows])
        if not np.isfinite(logits).all():
            raise ValueError('Invalid saved logits')
        ce = np.mean(np.logaddexp(logits[:, 0], logits[:, 1]) - logits[np.arange(len(y)), y])
        shifted = logits - logits.max(axis=1, keepdims=True)
        expected = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        if not np.allclose(expected, p, atol=1e-6, rtol=0):
            raise ValueError('Probabilities differ from saved logits')
        if not np.isclose(ce, info['metrics']['loss'], atol=1e-6, rtol=0):
            raise ValueError('CE differs from independently recomputed raw-logit loss')
    return info


def number(value):
    return 'N/A' if value is None else f'{value:.6f}'


def input_policy(info):
    if info.get('architecture') == 'ulmfit':
        config = info['config']
        return f"fastai: chunk {config['seq_len']}; max_len hidden {config['max_len']}"
    length = info.get('max_length')
    return f'WordPiece: cap {length}, fixed padding {length}' if length else 'N/A'


def overview_section(infos):
    rows = []
    for info in infos:
        metrics = info.get('metrics') or {}
        source = info.get('model_id') or info.get('config', {}).get('pretrained', {}).get('url')
        source = source or info.get('config', {}).get('pretrained', {}).get('model_id')
        rows.append([
            info['task_id'], info['status'], info.get('run_id', info.get('model_id')),
            info.get('architecture'), source, info.get('device_name', info.get('device')),
            metrics.get('samples'), info.get('batch_size'), info.get('precision'), input_policy(info),
        ])
    body = '<section><h2>1. Tổng quan và cấu hình</h2>' + table(
        ['Bài', 'Trạng thái', 'Model / run', 'Kiến trúc', 'Pretrained nguồn',
         'Thiết bị', 'Review test', 'Batch', 'Precision', 'Input'], rows)
    complete = [info for info in infos if info['status'] == 'completed']
    if complete:
        body += table(['Fingerprint', 'SHA-256'], list(complete[0]['data'].items()))
    for info in complete:
        if info['task_id'] == TASKS[1]:
            selection = info.get('selection', {})
            body += '<h3>Chọn checkpoint bằng validation</h3>' + table(
                ['Candidate', 'Run được chọn', 'Best global epoch', 'Best stage', 'Validation accuracy'],
                [[', '.join(selection.get('candidate_run_ids', RUNS)), info['run_id'],
                  info.get('best_epoch'), info.get('best_stage'),
                  number(selection.get('metrics', {}).get('accuracy'))]])
            body += '<p>Điểm validation ở bảng này chỉ giải thích lựa chọn checkpoint; '
            body += 'không phải kết quả test. Không chọn lại model hoặc độ dài bằng test.</p>'
    return body + '<p>Mapping cố định: 0 = negative, 1 = positive. Test nội bộ của CSV local.</p></section>'


def results_section(infos):
    rows = []
    for info in infos:
        metrics = info.get('metrics') or {}
        accuracy = metrics.get('accuracy')
        rows.append([
            info['task_id'], info['status'], metrics.get('samples'), number(metrics.get('loss')),
            f'{accuracy * 100:.2f}%' if accuracy is not None else 'N/A',
            *[number(metrics.get(key)) for key in ['precision_macro', 'recall_macro', 'f1_macro']],
            info.get('load_seconds'), info.get('forward_seconds'), info.get('evaluation_seconds'),
        ])
    return '<section><h2>2. Kết quả test</h2>' + table(
        ['Bài', 'Trạng thái', 'N', 'CE', 'Accuracy', 'Macro precision', 'Macro recall',
         'Macro F1', 'Nạp model (s)', 'Forward GPU/CPU (s)', 'Đánh giá + xuất artifact (s)'], rows
    ) + '<p>Thời gian đánh giá không gồm nạp model; gồm chuẩn bị loader, forward và xuất artifact. ' \
        'Đây là phép đo một lượt, hai pipeline có cách batching/giữ ngữ cảnh khác nhau.</p></section>'


def examples_section(info, examples):
    cm = info['metrics']['confusion_matrix']
    groups = [
        ('false_positive', 0, 'False positive: negative → positive', cm[0][1]),
        ('false_negative', 1, 'False negative: positive → negative', cm[1][0]),
        ('correct', 0, 'Dự đoán đúng — negative', cm[0][0]),
        ('correct', 1, 'Dự đoán đúng — positive', cm[1][1]),
    ]
    body = '<h3>Ví dụ đúng và sai</h3><p>Lỗi: tối đa 4/nhóm có confidence cao nhất, hòa thì '
    body += 'source index tăng dần. Đúng: tối đa 4/lớp, seed 42. Các ví dụ được chọn lọc, '
    body += 'không đại diện tỷ lệ lỗi toàn tập. Confidence chưa được hiệu chỉnh.</p>'
    for kind, label, title, available in groups:
        selected = [example for example in examples
                    if example['kind'] == kind and example['true_label'] == label]
        body += f'<h4>{title} — hiển thị {len(selected)}/{available} review</h4>'
        if not selected:
            body += '<p>Không có ví dụ trong nhóm này.</p>'
        for example in selected:
            anchor = f"{info['task_id']}_{example['source_index']}"
            summary = (f"{example['sample_id']} · true={CLASSES[example['true_label']]} · "
                       f"pred={CLASSES[example['predicted_label']]} · "
                       f"confidence={example['confidence']:.6f}")
            body += f'<details id="{anchor}"><summary>{escape(summary)}</summary>'
            body += table(['Source index', 'p_negative', 'p_positive'],
                          [[example['source_index'], number(example['p_negative']),
                            number(example['p_positive'])]])
            body += '<p>' + escape(example.get('cleaned_review', example['review'])) + '</p>'
            body += '<details><summary>Văn bản gốc trong CSV</summary><pre>'
            body += escape(example['review']) + '</pre></details></details>'
    return body


def nlp_section(info, examples):
    body = '<h3>Nhận xét NLP trên các ví dụ đã lưu</h3>'
    measured = [example for example in examples if 'nlp' in example]
    if not measured:
        return body + '<p>Bundle cũ chưa lưu đo đạc NLP; không suy đoán thông tin cắt token.</p>'
    rows = []
    for key, title in [('negation', 'Cue phủ định'), ('contrast', 'Cue tương phản')]:
        candidates = [example for example in measured if example['nlp'][key]]
        # Ưu tiên ví dụ lỗi để người đọc đối chiếu cue với cả review.
        candidates.sort(key=lambda example: (example['kind'] == 'correct', example['source_index']))
        if candidates:
            example = candidates[0]
            cue = example['nlp'][key][0]
            rows.append([title, example['sample_id'], example['kind'], cue['cue'], cue['context']])
        else:
            rows.append([title, 'N/A', 'Không thấy trong các ví dụ đã chọn', 'N/A', 'N/A'])
    body += table(['Hiện tượng', 'Review', 'Kết quả', 'Cue thực tế', 'Ngữ cảnh trích từ review'], rows)
    body += '<p>Cue được nhận diện bằng mẫu từ vựng, chưa xác nhận phạm vi phủ định hoặc '
    body += 'nguyên nhân model dự đoán sai. Cần đọc toàn văn trong ví dụ phía trên; '
    body += 'các số đo dưới đây chỉ thuộc các ví dụ được chọn.</p>'
    lengths = []
    for example in measured:
        analysis = example['nlp']
        lengths.append([
            example['sample_id'], analysis['characters'], analysis['whitespace_words'],
            analysis.get('wordpiece_tokens'), analysis.get('wordpiece_cap'),
            analysis.get('wordpiece_removed_tokens'),
        ])
    body += table(['Review', 'Ký tự sau cleanup', 'Từ tách bằng khoảng trắng',
                   'WordPiece đầy đủ, gồm CLS/SEP', 'Cap', 'Token nội dung bị cắt'], lengths)
    if info['architecture'] == 'ulmfit':
        body += '<p>ULMFiT xử lý review theo chunk fastai và giữ hidden theo max_len. '
        body += 'Đây là cơ chế riêng; không diễn giải max_len hidden như truncation WordPiece.</p>'
    else:
        cut = [example for example in measured if example['nlp']['wordpiece_removed_tokens'] > 0]
        body += f'<p>{len(cut)}/{len(measured)} ví dụ đã chọn vượt cap WordPiece. '
        body += 'Số token đo bằng tokenizer của chính checkpoint trước truncation; '
        body += 'không đưa chuỗi vượt giới hạn vào model. Khác biệt độ dài chưa chứng minh '
        body += 'lỗi do bị cắt, vì độ khó và nội dung review cũng có thể khác.</p>'
    return body


def branch_section(root, info):
    body = f'<section><h2>{escape(info["task_id"])}</h2>'
    if info['status'] != 'completed':
        return body + '<p>' + escape(info.get('reason', 'Chưa có test hoàn chỉnh.')) + '</p></section>'
    metrics = info['metrics']
    rows = [[name, number(metrics['per_class'][name]['precision']),
             number(metrics['per_class'][name]['recall']),
             number(metrics['per_class'][name]['f1-score']),
             int(metrics['per_class'][name]['support'])] for name in CLASSES]
    rows.append(['Macro avg', number(metrics['precision_macro']), number(metrics['recall_macro']),
                 number(metrics['f1_macro']), metrics['samples']])
    body += '<h3>Classification report</h3>' + table(
        ['Lớp', 'Precision', 'Recall', 'F1', 'Support'], rows)
    folder = root / 'test' / info['task_id']
    body += '<p>Confusion matrix: hàng = nhãn thật, cột = dự đoán; thứ tự negative, positive. '
    body += 'Biểu đồ phân phối đối chiếu số review thật và số dự đoán của từng lớp.</p>'
    for name in ['confusion_matrix.png', 'prediction_distribution.png']:
        encoded = base64.b64encode((folder / name).read_bytes()).decode()
        body += f'<img alt="{escape(name)}" src="data:image/png;base64,{encoded}">'
    examples = read_json(folder / 'examples.json')
    body += examples_section(info, examples) + nlp_section(info, examples)
    body += '<details><summary>Provenance, cấu hình và phép đo đầy đủ</summary><pre>'
    body += escape(json.dumps(info, ensure_ascii=False, indent=2)) + '</pre></details></section>'
    return body


def comparison_section(root, infos):
    if any(info['status'] != 'completed' for info in infos):
        return '<section><h2>Đối chiếu hai bài</h2><p>Chờ đủ kết quả hai nhánh để so sánh.</p></section>'
    first, second = infos
    rows = [prediction_rows(root / 'test' / info['task_id']) for info in infos]
    ids = [[int(row['source_index']) for row in group] for group in rows]
    if ids[0] != ids[1] or [row['true_label'] for row in rows[0]] != [row['true_label'] for row in rows[1]]:
        raise ValueError('Cannot compare different test rows/labels')
    correct = [np.array([int(row['correct']) for row in group], dtype=bool) for group in rows]
    paired = [
        ['Cả hai đúng', int((correct[0] & correct[1]).sum())],
        ['Chỉ Bài 1 đúng', int((correct[0] & ~correct[1]).sum())],
        ['Chỉ Bài 2 đúng', int((~correct[0] & correct[1]).sum())],
        ['Cả hai sai', int((~correct[0] & ~correct[1]).sum())],
    ]
    a, b = first['metrics'], second['metrics']
    errors = [metrics['samples'] - sum(np.diag(metrics['confusion_matrix']))
              for metrics in [a, b]]
    body = '<section><h2>3. Đối chiếu và nhận xét hai bài</h2>' + table(
        ['Chỉ số', 'Bài 1', 'Bài 2', 'Chênh lệch Bài 2 − Bài 1'], [
            ['Accuracy', f"{a['accuracy'] * 100:.2f}%", f"{b['accuracy'] * 100:.2f}%",
             f"{(b['accuracy'] - a['accuracy']) * 100:+.2f} điểm phần trăm"],
            ['Macro F1', number(a['f1_macro']), number(b['f1_macro']),
             f"{b['f1_macro'] - a['f1_macro']:+.6f}"],
            ['CE loss', number(a['loss']), number(b['loss']), f"{b['loss'] - a['loss']:+.6f}"],
            ['Review sai', *map(int, errors), int(errors[1] - errors[0])],
        ])
    body += table(['Kết quả trên cùng source index', 'Review'], paired)
    body += table(['Bài', 'Nguồn học sentiment', 'Cách xử lý dữ liệu LAB3'], [
        ['Bài 1', 'SST-2', 'Giữ nguyên model sentiment pretrained, suy luận trên IMDB local'],
        ['Bài 2', '40.000 review train IMDB local', 'Thích nghi/fine-tune; chọn checkpoint bằng validation'],
    ])
    body += '<p>Chênh lệch trên cùng 5.000 review phản ánh cả nguồn pretrained, '
    body += 'quy trình thích nghi, tokenizer và cách giữ ngữ cảnh. Không tách riêng tác động '
    body += 'kiến trúc bằng phép so sánh này; không dùng kết quả test để chọn lại model.</p>'
    return body + '</section>'


def build_prediction_report(report_root):
    root = Path(report_root)
    infos = []
    for task in TASKS:
        path = root / 'test' / task / 'test_metrics.json'
        infos.append(validate_bundle(path.parent) if path.exists()
                     else dict(task_id=task, status='pending', metrics=None))
    complete = [info for info in infos if info['status'] == 'completed']
    if len({json.dumps(info['data'], sort_keys=True) for info in complete}) > 1:
        raise ValueError('Cannot combine different test fingerprints')
    body = '<p>Báo cáo test từ JSON/CSV/PNG đã lưu; hình nhúng, mở offline. '
    body += 'N/A = chưa chạy hoặc chưa đo. Không có số liệu test giả cho nhánh chưa hoàn tất.</p>'
    body += overview_section(infos) + results_section(infos)
    body += ''.join(branch_section(root, info) for info in infos)
    body += comparison_section(root, infos)
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'Predict_Report.html'
    path.write_text(document('LAB3 · Test và phân tích dự đoán', body), encoding='utf-8')
    return path


def load_selection(corpus, selection_path):
    selection = read_json(selection_path)
    if selection['status'] != 'complete' or selection['candidate_run_ids'] != list(RUNS) or selection['is_smoke']:
        raise ValueError('Selection is incomplete or a smoke result')
    if selection['data'] != corpus.fingerprint:
        raise ValueError('Selection split/CSV differs')
    cp = Path(selection['checkpoint'])
    weights = cp / 'model.safetensors' if cp.is_dir() else cp
    if file_hash(weights) != selection['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    return selection, cp


def load_model(task, corpus, device, selection_path):
    """Nạp weights đã khóa; trả model, tokenizer và metadata, không train."""
    started = time.perf_counter()
    if task == TASKS[0]:
        model = hf_classifier(sentiment=True)
        tokenizer = hf_tokenizer(sentiment=True)
        metadata = dict(
            model_id=asset('sentiment')['model_id'], revision=asset('sentiment')['revision'],
            architecture='distilbert', max_length=BAI1_MAX_LENGTH,
        )
        if [model.config.id2label[index].lower() for index in [0, 1]] != CLASSES:
            raise ValueError('Unexpected pretrained label mapping')
    else:
        selection, checkpoint = load_selection(corpus, selection_path)
        config = selection['config']
        metadata = dict(
            run_id=selection['run_id'], architecture=selection['architecture'],
            max_length=config.get('max_length'), checkpoint=str(checkpoint),
            checkpoint_sha256=selection['checkpoint_sha256'],
            config=config, best_epoch=selection['best_epoch'],
        )
        metadata['selection'] = dict(
            candidate_run_ids=selection['candidate_run_ids'], metrics=selection['metrics'],
            source=str(selection_path.resolve()), sha256=file_hash(selection_path),
        )
        history_path = selection_path.parent / selection['run_id'] / 'history.json'
        if history_path.exists():
            history = read_json(history_path)
            if history['best_checkpoint_sha256'] != selection['checkpoint_sha256']:
                raise ValueError('Selection and history checkpoint differ')
            metadata['best_stage'] = history['best']['stage']
            metadata['trained_epochs'] = len(history['epochs'])
        if config['family'] == 'distilbert':
            from transformers import AutoTokenizer
            model = hf_classifier(folder=checkpoint)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        else:
            vocab = read_json(checkpoint.parent / 'vocab.json')
            model = ulm_classifier(len(vocab))
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True),
                                  strict=True)
            tokenizer = None
    model.to(device).float().requires_grad_(False).eval()
    sync(device)
    metadata['load_seconds'] = time.perf_counter() - started
    return model, tokenizer, metadata


def create_test_loader(corpus, tokenizer, metadata, device):
    """Cùng split test cho cả hai bài; ULMFiT mang theo source index để sắp lại."""
    indices = corpus.splits['test']
    if tokenizer is not None:
        dataset = WordPieceDataset(corpus, indices, tokenizer, metadata['max_length'])
        return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    cached = fastai_tokens(corpus)
    vocab = read_json(Path(metadata['checkpoint']).parent / 'vocab.json')
    if cached['vocab'] != vocab:
        raise ValueError('ULMFiT vocab changed')
    return classification_loader(
        corpus, cached, indices, BATCH_SIZE, device=device, include_indices=True
    )


@torch.inference_mode()
def evaluate(model, loader, corpus, device, *, wordpiece, task):
    """Logits [B,2] → CE/xác suất; đưa mọi dự đoán về thứ tự split gốc."""
    test_indices = corpus.splits['test']
    all_labels, all_probabilities, source_indices = [], [], []
    all_logits = []
    total_loss = 0.0
    forward_seconds = 0.0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    for batch_number, batch in enumerate(loader):
        if wordpiece:
            labels = batch.pop('labels').to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            start = batch_number * BATCH_SIZE
            indices = test_indices[start:start + len(labels)]
        else:
            token_ids, labels, indices = batch
            token_ids = token_ids.to(device)
            labels = labels.to(device)
            indices = indices.cpu().numpy()

        sync(device)
        started = time.perf_counter()
        output = model(**inputs) if wordpiece else model(token_ids)
        logits = output.logits if wordpiece else output[0]
        sync(device)
        forward_seconds += time.perf_counter() - started
        logits = logits.float()
        if logits.shape != (len(labels), 2) or not torch.isfinite(logits).all():
            raise ValueError('Invalid test logits')
        total_loss += float(torch.nn.functional.cross_entropy(logits, labels, reduction='sum'))
        all_probabilities.append(logits.softmax(-1).cpu().numpy())
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        source_indices.extend(map(int, indices))
        if (batch_number + 1) % 25 == 0:
            print(f'{task}: {len(source_indices)}/5000 reviews', flush=True)

    if len(source_indices) != 5000 or set(source_indices) != set(map(int, test_indices)):
        raise ValueError('Test sampler missing/repeated indices')
    positions = {int(index): position for position, index in enumerate(test_indices)}
    order = np.argsort([positions[index] for index in source_indices])
    probabilities = np.concatenate(all_probabilities)[order]
    labels = np.concatenate(all_labels)[order]
    if not np.array_equal(labels, corpus.labels[test_indices]):
        raise ValueError('Predictions/labels are misaligned')
    return dict(
        metrics=classification(labels, probabilities, total_loss / len(labels)),
        labels=labels, predictions=probabilities.argmax(1), probabilities=probabilities,
        logits=np.concatenate(all_logits)[order],
        forward_seconds=forward_seconds,
    )


def save_predictions(corpus, result, folder):
    rows = []
    for position, index in enumerate(corpus.splits['test']):
        probabilities = result['probabilities'][position]
        label = int(result['labels'][position])
        prediction = int(result['predictions'][position])
        rows.append(dict(
            sample_id=f'csv:{int(index):05d}', source_index=int(index), test_position=position,
            true_label=label, predicted_label=prediction,
            p_negative=float(probabilities[0]), p_positive=float(probabilities[1]),
            logit_negative=float(result['logits'][position, 0]),
            logit_positive=float(result['logits'][position, 1]),
            confidence=float(probabilities.max()), correct=int(label == prediction),
        ))
    save_csv(folder / 'test_predictions.csv', rows)
    return rows


def select_examples(rows, corpus):
    """Giữ chính sách ví dụ cũ: 4 lỗi confidence cao và 4 mẫu đúng mỗi lớp."""
    chosen = []
    for label in [0, 1]:
        wrong = [row for row in rows if row['true_label'] == label and not row['correct']]
        wrong.sort(key=lambda row: (-row['confidence'], row['source_index']))
        kind = 'false_positive' if label == 0 else 'false_negative'
        chosen.extend(dict(row, kind=kind) for row in wrong[:MAX_EXAMPLES])
        correct = [row for row in rows if row['true_label'] == label and row['correct']]
        rng = np.random.default_rng(SEED)
        selected = rng.choice(len(correct), size=min(MAX_EXAMPLES, len(correct)), replace=False)
        chosen.extend(dict(correct[index], kind='correct') for index in selected)
    return [dict(row, review=corpus.raw[row['source_index']]) for row in chosen]


def review_analysis(text, tokenizer=None, length=None):
    """Đo đúng văn bản/tokenizer dùng suy luận; cue chỉ phục vụ đọc ví dụ."""
    analysis = dict(characters=len(text), whitespace_words=len(text.split()))
    for name, pattern in [('negation', NEGATION), ('contrast', CONTRAST)]:
        analysis[name] = [dict(cue=match.group(0),
                               context=text[max(0, match.start() - 60):match.end() + 100])
                          for match in list(pattern.finditer(text))[:2]]
    if tokenizer is not None:
        tokens = tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)['input_ids']
        analysis.update(wordpiece_tokens=len(tokens), wordpiece_cap=length,
                        wordpiece_removed_tokens=max(0, len(tokens) - length))
    return analysis


def plot_confusion_matrix(confusion, path, title):
    figure, axis = plt.subplots(figsize=(5, 4))
    confusion = np.asarray(confusion)
    axis.imshow(confusion, cmap='Blues')
    for row in range(2):
        for column in range(2):
            value = confusion[row, column]
            axis.text(column, row, str(value), ha='center', va='center',
                      color='white' if value > confusion.max() / 2 else 'black')
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES,
             xlabel='Predicted', ylabel='True', title=title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_prediction_distribution(result, path, title):
    figure, axis = plt.subplots(figsize=(6, 4))
    x = np.arange(2)
    axis.bar(x - .17, np.bincount(result['labels'], minlength=2), width=.34, label='True')
    axis.bar(x + .17, np.bincount(result['predictions'], minlength=2), width=.34, label='Predicted')
    axis.set(xticks=x, xticklabels=CLASSES, ylabel='Reviews', title=title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def reuse_completed_bundle(task, corpus, folder, selection_path):
    path = folder / 'test_metrics.json'
    if not path.exists() or read_json(path)['status'] != 'completed':
        return False
    existing = validate_bundle(folder)
    if existing['data'] != corpus.fingerprint:
        raise ValueError('Existing test differs; choose another output root')
    if task == TASKS[0]:
        if existing['revision'] != asset('sentiment')['revision']:
            raise ValueError('Pretrained revision changed')
    else:
        selection, _ = load_selection(corpus, selection_path)
        if existing['checkpoint_sha256'] != selection['checkpoint_sha256']:
            raise ValueError('Existing test checkpoint differs')
    print(f'Reusing verified completed bundle: {task}', flush=True)
    return True


def test_task(task, corpus, device, report_root, selection_path):
    """Điều phối nạp model → evaluate → CSV/ảnh/JSON; không chọn lại model."""
    folder = report_root / 'test' / task
    if reuse_completed_bundle(task, corpus, folder, selection_path):
        return
    folder.mkdir(parents=True, exist_ok=True)
    model, tokenizer, metadata = load_model(task, corpus, device, selection_path)
    started = time.perf_counter()
    loader = create_test_loader(corpus, tokenizer, metadata, device)
    result = evaluate(model, loader, corpus, device, wordpiece=tokenizer is not None, task=task)
    rows = save_predictions(corpus, result, folder)
    examples = select_examples(rows, corpus)
    for example in examples:
        example['cleaned_review'] = clean(example['review'])
        example['nlp'] = review_analysis(example['cleaned_review'], tokenizer,
                                         metadata.get('max_length'))
    save_json(folder / 'examples.json', examples)
    plot_confusion_matrix(result['metrics']['confusion_matrix'],
                          folder / 'confusion_matrix.png', task)
    plot_prediction_distribution(result, folder / 'prediction_distribution.png', task)
    artifacts = ['test_predictions.csv', 'examples.json',
                 'confusion_matrix.png', 'prediction_distribution.png']
    info = dict(
        metadata, schema_version=2, task_id=task, status='completed', data=corpus.fingerprint,
        classes=CLASSES, metrics=result['metrics'], forward_seconds=result['forward_seconds'],
        evaluation_seconds=time.perf_counter() - started, device=str(device),
        precision='fp32', batch_size=BATCH_SIZE, versions=versions(),
        device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        prediction_source_sha256=file_hash(__file__),
        peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == 'cuda' else None,
        artifact_hashes={name: file_hash(folder / name) for name in artifacts},
    )
    save_json(folder / 'test_metrics.json', info)
    validate_bundle(folder)
    print(f'{task}: accuracy={result["metrics"]["accuracy"]:.4f}, '
          f'macro_F1={result["metrics"]["f1_macro"]:.4f}', flush=True)


@torch.inference_mode()
def predict_text(text, task, corpus, device, selection_path):
    """Demo văn bản nhập tay; không ghi vào metrics/report test."""
    model, tokenizer, metadata = load_model(task, corpus, device, selection_path)
    if tokenizer is not None:
        inputs = tokenizer(clean(text), return_tensors='pt', truncation=True,
                           max_length=metadata['max_length'])
        logits = model(**{key: value.to(device) for key, value in inputs.items()}).logits
    else:
        from fastai.text.all import tokenize_texts
        vocab = read_json(Path(metadata['checkpoint']).parent / 'vocab.json')
        mapping = {token: index for index, token in enumerate(vocab)}
        tokens = tokenize_texts([clean(text)], n_workers=0)[0]
        ids = [mapping.get(token, mapping['xxunk']) for token in tokens]
        logits = model(torch.tensor([ids], device=device))[0]
    probabilities = logits.float().softmax(-1)[0].cpu().tolist()
    return dict(task=task, label=CLASSES[int(np.argmax(probabilities))],
                p_negative=probabilities[0], p_positive=probabilities[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['bai1', 'bai2', 'all'], default='all')
    parser.add_argument('--text')
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--output-root', type=Path, default=REPORT_DIR)
    parser.add_argument('--selection', type=Path, default=SELECTION_PATH)
    args = parser.parse_args()
    report_root = args.output_root.resolve()
    if args.report_only:
        print(build_prediction_report(report_root))
        return

    corpus = Corpus()
    device = device_for(args.device)
    tasks = TASKS if args.task == 'all' else [TASKS[0 if args.task == 'bai1' else 1]]
    for task in tasks:
        try:
            if args.text:
                result = predict_text(args.text, task, corpus, device, args.selection)
                print(json.dumps(result, ensure_ascii=False))
            else:
                test_task(task, corpus, device, report_root, args.selection)
        except BaseException as exc:
            if (not args.text and isinstance(exc, FileNotFoundError) and args.task == 'all'
                    and task == TASKS[1] and not args.selection.exists()):
                save_json(report_root / 'test' / task / 'test_metrics.json', dict(
                    task_id=task, status='pending',
                    reason='Chưa có selection hoàn chỉnh sau training.', metrics=None,
                ))
                print('Bài 2 pending: training selection not available.', flush=True)
            else:
                path = report_root / 'test' / task / 'test_metrics.json'
                if not args.text and (not path.exists() or read_json(path)['status'] != 'completed'):
                    save_json(path, dict(
                        task_id=task, status='interrupted' if isinstance(exc, KeyboardInterrupt)
                        else 'failed', reason=repr(exc), metrics=None,
                    ))
                    build_prediction_report(report_root)
                raise
        finally:
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    if not args.text:
        print(build_prediction_report(report_root))


if __name__ == '__main__':
    main()
