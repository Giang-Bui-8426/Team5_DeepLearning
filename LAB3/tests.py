"""Functional preflight on real local reviews: tensor flow, freeze policy, memory and exact resume."""
import argparse
import gc
import json
from pathlib import Path

import torch
from fastai.text.all import CancelFitException, Callback, GradientClip

from data import Corpus, fastai_loaders, fastai_tokens
from metrics import BASE, file_hash, save_json, seed_all, tensor_hash
from model import ulm_learner
from TrainReport import RunRecorder
from train import ULMFiTTrainingCallback, DistilBERTTrainingCallback, train_distilbert


def native_lm(root, corpus, cached, resume=False, stop=False):
    from fastai.text.all import DataLoaders, LMDataLoader
    seed_all()
    # This fixture deliberately ends in a one-token LM chunk (the native TAR edge case).
    a, b = [cached['ids'][int(i)][:82] for i in corpus.splits['train'][:2]]
    train = LMDataLoader([a, b], bs=2, seq_len=80, shuffle=True, num_workers=0)
    valid = LMDataLoader([a, b], bs=2, seq_len=80, shuffle=False, num_workers=0)
    dls = DataLoaders(train, valid, device=torch.device('cuda'))
    dls.vocab = cached['vocab']
    dls.c = len(cached['vocab'])
    learner = ulm_learner(dls, lm=True, pretrained=True)
    learner.to_fp16()
    learner.model.cuda()
    learner.unfreeze()
    recorder = RunRecorder(
        'ulmfit', dict(is_smoke=True, test='resume_one_token_chunk'), root / 'reports',
        data=corpus.fingerprint, resume=resume, source_path=Path(__file__),
    )
    history = recorder.history
    state = None
    if resume:
        state = torch.load(root / 'checkpoints/ulmfit/last_state.pt',
                           map_location='cpu', weights_only=False)
        history = state['history']
        recorder.history = history
        native = torch.load(root / 'checkpoints/ulmfit/last_checkpoint.pth',
                            map_location='cuda', weights_only=False)
        learner.model.load_state_dict(native['model'], strict=True)
        learner.opt.load_state_dict(native['opt'])
    callback = ULMFiTTrainingCallback(recorder, 1, 2, torch.device('cuda'), state)

    class StopAfterSave(Callback):
        order = 80

        def after_epoch(self):
            if self.epoch == 0:
                raise CancelFitException()
    with learner.no_bar(), learner.no_logging():
        learner.fit_one_cycle(2, lr_max=1e-3, start_epoch=1 if resume else 0, cbs=[GradientClip(.25), callback, *([StopAfterSave()] if stop else [])],
                              moms=(.8, .7, .8), pct_start=.25, div=25., div_final=100000., wd=.1)
    result = {k: v.detach().cpu().clone() for k, v in learner.model.state_dict().items()}
    callback.writer.close()
    learner.model.cpu()
    return result, history


def compare_weights(a, b):
    if set(a) != set(b):
        raise AssertionError('State dict keys differ')
    worst = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    for k in a:
        if not torch.allclose(a[k], b[k], atol=1e-6, rtol=1e-5):
            raise AssertionError(f'Resume weights differ at {k}, max_abs={worst}')
    return worst


def preflight(corpus, cached):
    seed_all()
    dls = fastai_loaders(corpus, cached, False, 'cuda')
    learner = ulm_learner(dls)
    learner.model.cuda()
    model = learner.model
    signature = tensor_hash(model)
    policies = {}
    for name, freeze in [('head', 'freeze'), ('last', -2), ('last_two', -3), ('all', 'all')]:
        if freeze == 'freeze':
            learner.freeze()
        elif freeze == 'all':
            learner.unfreeze()
        else:
            learner.freeze_to(freeze)
        policies[name] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert tensor_hash(model) == signature
    assert policies['head'] < policies['last'] < policies['last_two'] < policies['all']
    x, y = dls.one_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.)
    torch.cuda.reset_peak_memory_stats()
    scaler = torch.amp.GradScaler('cuda')
    with torch.autocast('cuda', dtype=torch.float16):
        logits, raw, out = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.float(), y) + 2 * out.float().pow(2).mean() + raw[:, 1:].sub(raw[:, :-1]).float().pow(2).mean()
    assert logits.shape == (16, 2) and torch.isfinite(loss)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    result = dict(classifier_longest_batch=list(
        x.shape), peak_cuda_mib=torch.cuda.max_memory_allocated() / 1024**2, trainable_parameters=policies)
    model.cpu()
    del optimizer, scaler, logits, raw, out, loss, x, y, learner, model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, default=BASE / 'smoke/verification')
    args = parser.parse_args()
    root = args.output_root.resolve()
    if (root / 'verification.json').exists():
        raise FileExistsError('Use a new output root for a new preflight')
    corpus = Corpus()
    cached = fastai_tokens(corpus)
    results = {'data': corpus.fingerprint}
    results['ulmfit_memory_freeze'] = preflight(corpus, cached)
    full, history = native_lm(root / 'lm_continuous', corpus, cached)
    partial, _ = native_lm(root / 'lm_resumed', corpus, cached, stop=True)
    del partial
    gc.collect()
    torch.cuda.empty_cache()
    resumed, resumed_history = native_lm(root / 'lm_resumed', corpus, cached, resume=True)
    results['fastai_resume_max_abs_difference'] = compare_weights(full, resumed)
    assert len(history['epochs']) == len(resumed_history['epochs']) == 2
    del full, resumed
    gc.collect()
    torch.cuda.empty_cache()
    device = torch.device('cuda')
    train_distilbert(root / 'hf_continuous', 'distilbert_256', corpus, device, smoke=True)
    original = DistilBERTTrainingCallback.on_save

    def interrupt(self, *a, **kw):
        original(self, *a, **kw)
        raise KeyboardInterrupt('Intentional resume verification after committed checkpoint')
    DistilBERTTrainingCallback.on_save = interrupt
    try:
        try:
            train_distilbert(root / 'hf_resumed', 'distilbert_256', corpus, device, smoke=True)
        except KeyboardInterrupt:
            pass
    finally:
        DistilBERTTrainingCallback.on_save = original
    train_distilbert(root / 'hf_resumed', 'distilbert_256', corpus, device, resume=True, smoke=True)
    from safetensors.torch import load_file
    paths = [root / r / 'checkpoints/distilbert_256/checkpoint-8/model.safetensors' for r in ['hf_continuous', 'hf_resumed']]
    results['trainer_resume_max_abs_difference'] = compare_weights(
        *[load_file(str(p)) for p in paths])
    train_distilbert(root / 'hf_continuous', 'distilbert_512', corpus, device, smoke=True)
    pair = [json.loads((root / 'hf_continuous/reports' / r / 'history.json').read_text('utf-8'))
            for r in ['distilbert_256', 'distilbert_512']]
    assert pair[0]['initial_state_sha256'] == pair[1]['initial_state_sha256']
    results['distilbert_same_initial_state_sha256'] = pair[0]['initial_state_sha256']
    results['distilbert_512_peak_cuda_mib'] = max(e['peak_cuda_mib'] for e in pair[1]['epochs'])
    results['source_sha256'] = {p.name: file_hash(p) for p in BASE.glob('*.py')}
    results['status'] = 'passed'
    save_json(root / 'verification.json', results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
