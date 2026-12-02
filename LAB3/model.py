"""Native fastai AWD-LSTM and Hugging Face classifiers; explicit pretrained assets."""
import argparse
import os
import tarfile
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from metrics import BASE, file_hash, read_json, save_json
from fastai.callback.rnn import RNNRegularizer

BASE_ID = 'distilbert/distilbert-base-uncased'
SENTIMENT_ID = 'distilbert/distilbert-base-uncased-finetuned-sst-2-english'
ASSETS = BASE / 'data/pretrained'
BASE_REV = '12040accade4e8a0f71eabdb258fecc2e7e948be'
WT_URL = 'https://s3.amazonaws.com/fast-ai-modelzoo/wt103-fwd.tgz'

# Tham số kiến trúc; lịch học và batch size được cấu hình trong train.py.
LM_CONFIG = dict(seq_len=80, drop_mult=1.0, wd=0.1)
CLASSIFIER_CONFIG = dict(seq_len=72, max_len=1440, drop_mult=0.5, wd=0.01)


class SafeRNNRegularizer(RNNRegularizer):
    """Giữ AR/TAR native; bỏ TAR khi chunk chỉ có một token để tránh NaN."""

    def after_loss(self):
        beta = self.beta
        if self.rnn.raw_out.shape[1] < 2:
            self.beta = 0.0
        try:
            super().after_loss()
        finally:
            self.beta = beta


def prepare_assets():
    import requests
    from huggingface_hub import HfApi, snapshot_download
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / 'manifest.json'
    manifest = read_json(path) if path.exists() else {}
    for key, model_id in [('base', BASE_ID), ('sentiment', SENTIMENT_ID)]:
        if key in manifest:
            for name, digest in manifest[key]['hashes'].items():
                if file_hash(ASSETS / name) != digest:
                    raise ValueError('Pretrained asset changed')
            continue
        revision = BASE_REV if key == 'base' else HfApi().model_info(model_id).sha
        folder = Path(snapshot_download(model_id, revision=revision, cache_dir=ASSETS / 'hub',
                      allow_patterns=['*.json', 'vocab.txt', 'model.safetensors']))
        if not (folder / 'model.safetensors').is_file():
            raise FileNotFoundError('Expected safetensors weights')
        files = [p for p in folder.iterdir() if p.is_file()]
        manifest[key] = dict(model_id=model_id, revision=revision, path=str(folder.relative_to(ASSETS)),
                             hashes={str(p.relative_to(ASSETS)): file_hash(p) for p in files})
        save_json(path, manifest)
        print(f'Prepared {key}: {revision}', flush=True)
    if 'ulmfit' not in manifest:
        archive = ASSETS / 'wt103-fwd.tgz'
        if not archive.exists():
            response = requests.get(WT_URL, stream=True, timeout=(20, 180))
            response.raise_for_status()
            tmp = archive.with_suffix('.download')
            total = 0
            with tmp.open('wb') as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
                    total += len(chunk)
                    if total // (25 * 1024 * 1024) != (total - len(chunk)) // (25 * 1024 * 1024):
                        print(f'AWD-LSTM downloaded {total // 1024 // 1024} MiB', flush=True)
            tmp.replace(archive)
        with tarfile.open(archive) as tar:
            tar.extractall(ASSETS / 'ulmfit', filter='data')
        weights = next((ASSETS / 'ulmfit').rglob('*.pth'))
        vocab = next((ASSETS / 'ulmfit').rglob('*.pkl'))
        manifest['ulmfit'] = dict(url=WT_URL, weights=str(weights.relative_to(ASSETS)), vocab=str(vocab.relative_to(ASSETS)),
                                  hashes={str(p.relative_to(ASSETS)): file_hash(p) for p in [weights, vocab]})
        save_json(path, manifest)
        print('Prepared WikiText-103 forward LM', flush=True)
    return manifest


def asset(key):
    manifest = read_json(ASSETS / 'manifest.json')
    if key not in manifest:
        raise FileNotFoundError(f'Run model.py --prepare first: {key}')
    return manifest[key]


def hf_tokenizer(sentiment=False):
    from transformers import AutoTokenizer
    info = asset('sentiment' if sentiment else 'base')
    return AutoTokenizer.from_pretrained(ASSETS / info['path'], local_files_only=True, use_fast=True)


def hf_classifier(sentiment=False, folder=None):
    from transformers import AutoModelForSequenceClassification
    if folder is not None:
        source = Path(folder)
    else:
        source = ASSETS / asset('sentiment' if sentiment else 'base')['path']
    kwargs = {} if sentiment or folder else dict(
        num_labels=2, id2label={0: 'negative', 1: 'positive'}, label2id={'negative': 0, 'positive': 1})
    return AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True, **kwargs)


def ulm_learner(dls, lm=False, pretrained=False, encoder=None):
    """Dựng learner native; state_dict giữ nguyên định dạng fastai đã lưu."""
    from fastai.text.all import AWD_LSTM, CrossEntropyLossFlat, language_model_learner, text_classifier_learner
    kwargs = dict(path=BASE, pretrained=False, alpha=2., beta=1.)
    if lm:
        learn = language_model_learner(
            dls, AWD_LSTM, drop_mult=LM_CONFIG['drop_mult'], wd=LM_CONFIG['wd'], **kwargs
        )
        if pretrained:
            info = asset('ulmfit')
            learn.load_pretrained(ASSETS / info['weights'], ASSETS / info['vocab'])
    else:
        learn = text_classifier_learner(
            dls, AWD_LSTM, n_out=2, loss_func=CrossEntropyLossFlat(),
            **CLASSIFIER_CONFIG, **kwargs
        )
        if encoder:
            import torch
            learn.model[0].module.load_state_dict(torch.load(
                encoder, map_location='cpu', weights_only=True), strict=True)
            learn.freeze()
    learn.remove_cb(RNNRegularizer)
    learn.add_cb(SafeRNNRegularizer(alpha=2., beta=1.))
    return learn


def set_trainable(learner, policy):
    """Mở khóa nhóm native, không khởi tạo lại encoder hoặc head đã học."""
    if policy == 'all':
        learner.unfreeze()
    elif policy == 'freeze':
        learner.freeze()
    else:
        learner.freeze_to(policy)


def ulm_classifier(vocab_size):
    """Kiến trúc inference giống TextLearner, không cần tạo loader để nạp model."""
    from fastai.text.all import AWD_LSTM, get_text_classifier
    return get_text_classifier(
        AWD_LSTM, vocab_size, 2, seq_len=CLASSIFIER_CONFIG['seq_len'],
        max_len=CLASSIFIER_CONFIG['max_len'], drop_mult=CLASSIFIER_CONFIG['drop_mult'],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    if parser.parse_args().prepare:
        prepare_assets()


if __name__ == '__main__':
    main()
