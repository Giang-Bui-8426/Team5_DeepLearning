"""Three specified runs, native fastai/Trainer checkpoints, TensorBoard and HTML."""
import argparse
import gc
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# Nút Run có thể dùng Python hệ thống; chuyển sang môi trường riêng của LAB3.
if __name__ == '__main__':
    venv_python = Path(__file__).resolve().parent / '.venv' / (
        'Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        print(f'Using LAB3 Python: {venv_python}', flush=True)
        child = subprocess.Popen([str(venv_python), '-u',
                                  str(Path(__file__).resolve()), *sys.argv[1:]])
        try:
            while True:
                try:
                    raise SystemExit(child.wait(timeout=.2))
                except subprocess.TimeoutExpired:
                    pass
        except KeyboardInterrupt:
            try:
                child.wait(timeout=3)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                if os.name == 'nt':
                    import psutil
                    try:
                        parent = psutil.Process(child.pid)
                        for process in [*reversed(parent.children(recursive=True)), parent]:
                            try:
                                process.kill()
                            except psutil.NoSuchProcess:
                                pass
                    except psutil.NoSuchProcess:
                        pass
                else:
                    child.terminate()
                child.wait()
            raise SystemExit(130)

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from fastai.text.all import Callback, CancelFitException, GradientClip
from transformers import Trainer, TrainerCallback, TrainingArguments

from data import Corpus, WordPieceDataset, fastai_loaders, fastai_tokens
from metrics import (BASE, RUNS, classification, classification_cm, device_for, file_hash,
                     read_json, restore_rng, rng_state, save_csv, save_json, save_torch,
                     seed_all, sync, tensor_hash)
from model import (CLASSIFIER_CONFIG, LM_CONFIG, asset, hf_classifier, hf_tokenizer,
                   set_trainable, ulm_learner)
from TrainReport import RunRecorder

SEED = 42
OUTPUT_ROOT = BASE / 'runs' / 'epochs5_20261119'
NUM_WORKERS = 0
PATIENCE = 2
LOG_EVERY = 100
ULMFIT_GRAD_NORM = 0.25
DISTILBERT_GRAD_NORM = 1.0
ONE_CYCLE_CONFIG = dict(pct_start=.25, div=25., div_final=100000., moms=(.8, .7, .8))

# name, số epoch, LR cực đại, nhóm được mở khóa.
STAGES = [
    ('lm_warmup', 1, 1e-2, 'freeze'),
    ('lm_adapt', 5, 1e-3, 'all'),
    ('cls_head', 1, 2e-2, 'freeze'),
    ('cls_last', 1, 1e-2, -2),
    ('cls_last_two', 1, 5e-3, -3),
    ('cls_full', 3, 1e-3, 'all'),
]

DISTILBERT_CONFIG = dict(
    family='distilbert', padding='max_length', seed=SEED,
    batch_size=16, eval_batch_size=32, gradient_accumulation=1,
    epochs=5, learning_rate=2e-5, warmup_steps=500, weight_decay=.01,
)
CONFIG_PARAMETER = [
    dict(name='ulmfit', family='ulmfit', seed=SEED, batch_size=16, eval_batch_size=32,
         seq_len=CLASSIFIER_CONFIG['seq_len'], max_len=CLASSIFIER_CONFIG['max_len'],
         lm_seq_len=LM_CONFIG['seq_len'], stages=[list(stage) for stage in STAGES]),
    dict(name='distilbert_256', max_length=256, **DISTILBERT_CONFIG),
    dict(name='distilbert_512', max_length=512, **DISTILBERT_CONFIG),
]


def experiment_config(name, smoke=False):
    """Đóng gói cấu hình run, giữ schema của checkpoint/history hiện có."""
    if isinstance(name, dict):
        config = dict(name)
    else:
        config = next(dict(item) for item in CONFIG_PARAMETER if item['name'] == name)
    config.pop('name')
    config['is_smoke'] = smoke
    config['pretrained'] = asset('ulmfit' if config['family'] == 'ulmfit' else 'base')
    if smoke and config['family'] == 'distilbert':
        config['epochs'] = 2
    return config


def load_checkpoint(learner, checkpoint_path, device):
    """Nạp model/optimizer native fastai; RNG/sampler do callback khôi phục."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    learner.model.load_state_dict(checkpoint['model'], strict=True)
    learner.opt.load_state_dict(checkpoint['opt'])


def best_score(entry):
    return entry['validation']['accuracy']


def log_tensorboard(writer, entry):
    for group in ['train', 'validation']:
        values = entry[group]
        writer.add_scalar(f'Loss/{group}_ce', values['loss'], entry['epoch'])
        writer.add_scalar(
            f'{"LM/token_accuracy" if entry["task"] == "lm" else "Accuracy"}/{group}', values['accuracy'], entry['epoch'])
        if 'f1_macro' in values:
            writer.add_scalar(f'F1/{group}_macro', values['f1_macro'], entry['epoch'])
        if 'perplexity' in values:
            writer.add_scalar(f'LM/perplexity_{group}', values['perplexity'], entry['epoch'])
    for i, lr in enumerate(entry['lr']):
        writer.add_scalar(f'Learning_rate/group_{i}', lr, entry['epoch'])
    writer.add_scalar('Time/epoch_seconds', entry['seconds'], entry['epoch'])
    writer.flush()
    print(f'{entry["run_id"]} / {entry["stage"]} epoch {entry["epoch"]}: '
          f'train_ce={entry["train"]["loss"]:.4f}, val_ce={entry["validation"]["loss"]:.4f}, '
          f'val_accuracy={entry["validation"]["accuracy"]:.4f}, seconds={entry["seconds"]:.1f}', flush=True)


class ULMFiTTrainingCallback(Callback):
    """Đo metrics và lưu checkpoint tại cuối epoch do fastai điều phối."""
    order = 10.5  # After AMP unscale, before native GradientClip (order 11).

    def __init__(self, recorder, stage_index, total_epochs, device, resume_state=None):
        self.recorder = recorder
        self.root = recorder.report_dir.parent
        self.history = recorder.history
        self.stage_index = stage_index
        self.total_epochs = total_epochs
        self.device = device
        self.stage = STAGES[stage_index][0]
        self.is_lm = stage_index < 2
        self.checkpoint_dir = self.root / 'checkpoints' / 'ulmfit'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.root / 'logs' / 'ulmfit' / self.stage))
        self.resume_state = resume_state
        self.stage_best = resume_state['stage_best'] if resume_state else None
        self.best_val_loss = resume_state['es_loss'] if resume_state else float('inf')
        self.bad_epochs = resume_state['bad'] if resume_state else 0
        self.stage_done = False

    def before_fit(self):
        if self.resume_state:
            state = self.resume_state
            if state['scaler'] and getattr(self.learn, 'scaler', None):
                self.learn.scaler.load_state_dict(state['scaler'])
            restore_rng(state['rng'])
            self.learn.train_iter = state.get('stage_train_iter', 0)
            for dl, key in zip(self.dls.loaders, ['train_rng', 'valid_rng']):
                if key in state:
                    dl.rng.setstate(state[key])
                if key + '_items' in state:
                    dl.items.reindex(state[key + '_items'])
                    dl.lens.reindex(dl.items.idxs)
                    dl.make_chunks()

    def reset_counts(self):
        self.sample_count = self.correct_count = 0
        self.loss_sum = self.objective_sum = 0.
        self.confusion_matrix = np.zeros((2, 2), dtype=np.int64)

    def before_epoch(self):
        sync(self.device)
        self.started_epoch = time.perf_counter()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

    def before_train(self):
        self.reset_counts()

    def before_validate(self):
        self.reset_counts()
        sync(self.device)
        self.valid_started = time.perf_counter()

    def after_loss(self):
        y = self.y.detach()
        n = y.numel()
        pred = self.pred.detach().argmax(-1)
        loss = float(self.loss.detach())
        if not math.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss in {self.stage}')
        self.sample_count += n
        self.loss_sum += loss * n
        self.correct_count += int((pred == y).sum())
        if self.training:
            objective = float(self.loss_grad.detach())
            if not math.isfinite(objective):
                raise FloatingPointError('Non-finite regularized training objective')
            self.objective_sum += objective * n
        if not self.is_lm:
            self.confusion_matrix += torch.bincount((y.flatten() * 2 + pred.flatten()).cpu(),
                                                    minlength=4).reshape(2, 2).numpy()

    def before_step(self):
        norms = [p.grad.detach().float().norm(2)
                 for p in self.model.parameters() if p.grad is not None]
        if norms:
            norm = float(torch.stack(norms).norm(2))
            self.writer.add_scalar('Gradient_norm/before_clip', norm, self.train_iter)

    def after_batch(self):
        if self.training:
            self.history['global_step'] = self.history.get('global_step', 0) + 1
            if (self.iter + 1) % LOG_EVERY == 0:
                print(
                    f'ulmfit/{self.stage} batch {self.iter + 1}/{self.n_iter}, CE={float(self.loss.detach()):.4f}', flush=True)

    def result(self):
        if not self.sample_count:
            raise ValueError('No samples in epoch')
        if not self.is_lm:
            return classification_cm(self.confusion_matrix, self.loss_sum / self.sample_count)
        loss = self.loss_sum / self.sample_count
        return dict(samples=self.sample_count, loss=loss, accuracy=self.correct_count / self.sample_count,
                    perplexity=math.exp(loss) if loss < 700 else None)

    def after_train(self):
        self.train_result = self.result()
        sync(self.device)
        self.train_seconds = time.perf_counter() - self.started_epoch
        self.train_result['objective'] = self.objective_sum / self.sample_count

    def after_validate(self):
        self.valid_result = self.result()
        sync(self.device)
        self.valid_seconds = time.perf_counter() - self.valid_started

    def after_epoch(self):
        # fastai's start_epoch uses SkipToEpoch: after_epoch also fires for skipped epochs.
        if self.resume_state and self.epoch < self.resume_state['next_epoch']:
            return
        sync(self.device)
        entry = dict(
            run_id='ulmfit', stage=self.stage, task='lm' if self.is_lm else 'sentiment',
            epoch=len(self.history['epochs']) + 1, stage_epoch=self.epoch + 1,
            global_step=self.history.get('global_step', 0),
            trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            train=self.train_result, validation=self.valid_result,
            seconds=time.perf_counter() - self.started_epoch,
            train_seconds=self.train_seconds, validation_seconds=self.valid_seconds,
            lr=[float(group['lr']) for group in self.opt.hypers],
            peak_cuda_mib=torch.cuda.max_memory_allocated(self.device) / 1024**2
            if self.device.type == 'cuda' else None,
        )
        if self.stage_best is None:
            better = True
        elif self.is_lm:
            better = entry['validation']['loss'] < self.stage_best['validation']['loss']
        else:
            better = best_score(entry) > best_score(self.stage_best)
        if better:
            self.stage_best = entry
            save_torch(self.checkpoint_dir / f'{self.stage}_best.pth', self.model.state_dict())
        is_best = self.recorder.log_epoch(entry)
        if is_best:
            if self.is_lm:
                save_torch(self.checkpoint_dir / 'lm_best.pth', self.model.state_dict())
                save_torch(self.checkpoint_dir / 'lm_encoder.pth', self.model[0].state_dict())
            else:
                save_torch(self.checkpoint_dir / 'checkpoint_best.pth', self.model.state_dict())
        if entry['validation']['loss'] < self.best_val_loss:
            self.best_val_loss = entry['validation']['loss']
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        stop = self.stage_index in [1, 5] and self.bad_epochs >= PATIENCE
        self.stage_done = stop or self.epoch + 1 >= self.total_epochs
        self.history['early_stopped'] = self.history.get('early_stopped', False) or stop
        self.save_checkpoint()
        self.recorder.save()
        log_tensorboard(self.writer, entry)
        self.writer.add_scalar('Loss/train_objective',
                               self.train_result['objective'], entry['epoch'])
        self.recorder.write_report()
        if stop:
            raise CancelFitException()

    def save_checkpoint(self):
        """Last luôn lưu weights/optimizer cùng epoch với RNG, scaler và sampler."""
        native = self.checkpoint_dir / 'last_checkpoint.pth'
        save_torch(native, dict(model=self.model.state_dict(), opt=self.opt.state_dict()))
        state = dict(
            stage_index=self.stage_index, next_epoch=self.epoch + 1,
            stage_done=self.stage_done, stage_train_iter=int(self.train_iter),
            history=self.history, stage_best=self.stage_best,
            es_loss=self.best_val_loss, bad=self.bad_epochs,
            rng=rng_state(),
            scaler=self.learn.scaler.state_dict() if getattr(self.learn, 'scaler', None) else None,
            native_sha256=file_hash(native),
        )
        for dl, key in zip(self.dls.loaders, ['train_rng', 'valid_rng']):
            state[key] = dl.rng.getstate()
            if self.is_lm:
                state[key + '_items'] = list(dl.items.idxs)
        save_torch(self.checkpoint_dir / 'last_state.pt', state)


def train_ulmfit(root, corpus, device, resume=False, smoke=False, config=None):
    """LM adaptation → head → mở dần encoder; các stage tiếp tục từ best trước đó."""
    config = experiment_config(config or 'ulmfit', smoke)
    recorder = RunRecorder('ulmfit', config, root / 'reports', data=corpus.fingerprint,
                           resume=resume, source_path=__file__)
    history = recorder.history
    if history['status'] in ['completed', 'early_stopped']:
        return history
    checkpoint_dir = root / 'checkpoints' / 'ulmfit'
    state = None
    if resume and (checkpoint_dir / 'last_state.pt').exists():
        state = torch.load(checkpoint_dir / 'last_state.pt', map_location='cpu', weights_only=False)
        if file_hash(checkpoint_dir / 'last_checkpoint.pth') != state['native_sha256']:
            raise ValueError('Incomplete native checkpoint/state pair')
        history = state['history']
        recorder.history = history
    history['status'] = 'running'
    recorder.save()
    seed_all(config['seed'])
    if state and state['stage_done']:
        restore_rng(state['rng'])
    cached = fastai_tokens(corpus)
    train_idx = corpus.splits['train'][:64] if smoke else None
    val_idx = corpus.splits['validation'][:32] if smoke else None
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_json(checkpoint_dir / 'vocab.json', cached['vocab'])
    learner = None
    try:
        for i, (stage, epochs, lr, freeze) in enumerate(STAGES):
            total = 1 if smoke else epochs
            if state and (i < state['stage_index'] or i == state['stage_index'] and state['stage_done']):
                continue
            lm = i < 2
            if learner is not None:
                learner.model.cpu()
                del learner
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            dls = fastai_loaders(
                corpus, cached, lm, device, train_idx, val_idx,
                batch_size=config['batch_size'],
                eval_batch_size=config['batch_size'] if lm else config['eval_batch_size'],
            )
            learner = ulm_learner(dls, lm=lm, pretrained=i == 0 and not state)
            if device.type == 'cuda':
                learner.to_fp16()
            learner.model.to(device)
            history.setdefault('parameters', {})['lm' if lm else 'classifier'] = sum(
                p.numel() for p in learner.model.parameters())
            if not (state and i == state['stage_index']):
                if i == 1 or i > 2:
                    learner.model.load_state_dict(torch.load(
                        checkpoint_dir / f'{STAGES[i - 1][0]}_best.pth', map_location=device, weights_only=True), strict=True)
                if i == 2:
                    learner.model[0].module.load_state_dict(torch.load(
                        checkpoint_dir / 'lm_encoder.pth', map_location=device, weights_only=True), strict=True)
            learner.opt = None
            learner.create_opt()
            set_trainable(learner, freeze)
            resume_state = state if state and i == state['stage_index'] else None
            if resume_state:
                load_checkpoint(learner, checkpoint_dir / 'last_checkpoint.pth', device)
            callback = ULMFiTTrainingCallback(recorder, i, total, device, resume_state)
            rates = [lr / 2.6**(4 - j) for j in range(5)] if i >= 3 else lr
            print(
                f'Beginning ulmfit/{stage}; trainable={sum(p.numel() for p in learner.model.parameters() if p.requires_grad)}', flush=True)
            with learner.no_bar(), learner.no_logging():
                learner.fit_one_cycle(total, lr_max=rates, **ONE_CYCLE_CONFIG,
                                      wd=LM_CONFIG['wd'] if lm else CLASSIFIER_CONFIG['wd'],
                                      start_epoch=resume_state['next_epoch'] if resume_state else 0,
                                      cbs=[GradientClip(ULMFIT_GRAD_NORM), callback])
            callback.writer.close()
            state = None
        history['best_checkpoint'] = str(checkpoint_dir / 'checkpoint_best.pth')
        history['best_checkpoint_sha256'] = file_hash(history['best_checkpoint'])
        recorder.finish()
    except BaseException as exc:
        history.update(status='interrupted' if isinstance(
            exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        raise
    finally:
        recorder.save()
        recorder.write_report()
    return history


class DistilBERTTrainingCallback(TrainerCallback):
    """Nối events của Trainer với recorder và TensorBoard chung."""

    def __init__(self, recorder, device):
        self.recorder = recorder
        self.root = recorder.report_dir.parent
        self.history = recorder.history
        self.device = device
        self.writer = SummaryWriter(str(self.root / 'logs' / recorder.name / 'sentiment'))
        self.bad_epochs = 0
        self.best_val_loss = float('inf')

    def on_epoch_begin(self, args, state, control, **kwargs):
        sync(self.device)
        self.started = time.perf_counter()
        self.trainer.train_confusion_matrix = np.zeros((2, 2), dtype=np.int64)
        self.trainer.train_loss_sum = 0.
        self.trainer.train_sample_count = 0
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        sync(self.device)
        trainer = self.trainer
        validation = dict(
            samples=metrics['eval_samples'], loss=metrics['eval_loss'],
            accuracy=metrics['eval_accuracy'], f1_macro=metrics['eval_f1_macro'],
            precision_macro=metrics['eval_precision_macro'], recall_macro=metrics['eval_recall_macro'],
            per_class=metrics['eval_per_class'], confusion_matrix=metrics['eval_confusion_matrix'],
        )
        entry = dict(
            run_id=self.history['run_id'], stage='sentiment', task='sentiment',
            epoch=int(round(state.epoch)), stage_epoch=int(round(state.epoch)),
            train=classification_cm(trainer.train_confusion_matrix,
                                    trainer.train_loss_sum / trainer.train_sample_count),
            validation=validation, seconds=time.perf_counter() - self.started,
            validation_seconds=trainer.validation_seconds,
            lr=[float(group['lr']) for group in kwargs['optimizer'].param_groups],
            global_step=state.global_step,
            peak_cuda_mib=torch.cuda.max_memory_allocated(self.device) / 1024**2
            if self.device.type == 'cuda' else None,
        )
        self.recorder.log_epoch(entry)
        if validation['loss'] < self.best_val_loss:
            self.best_val_loss = validation['loss']
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        if self.bad_epochs >= PATIENCE:
            control.should_training_stop = True
        self.history['early_stopped'] = bool(
            control.should_training_stop and state.epoch < args.num_train_epochs)
        log_tensorboard(self.writer, entry)
        return control

    def on_save(self, args, state, control, **kwargs):
        folder = Path(args.output_dir) / f'checkpoint-{state.global_step}'
        self.history['last_checkpoint'] = str(folder)
        save_torch(folder / 'lab_state.pt', dict(history=self.history,
                   bad=self.bad_epochs, es_loss=self.best_val_loss))
        self.recorder.save()
        self.recorder.write_report()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            print(f'{self.history["run_id"]} step {state.global_step}: {logs}', flush=True)
            if 'grad_norm' in logs:
                self.writer.add_scalar('Gradient_norm/before_clip',
                                       logs['grad_norm'], state.global_step)


class SentimentTrainer(Trainer):
    """Giữ vòng train native; chỉ tích lũy metrics train và thời gian validation."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, output = super().compute_loss(model, inputs, return_outputs=True,
                                            num_items_in_batch=num_items_in_batch)
        if model.training:
            y = inputs['labels'].detach()
            pred = output.logits.detach().argmax(-1)
            n = len(y)
            self.train_confusion_matrix += torch.bincount(
                (2 * y + pred).cpu(), minlength=4).reshape(2, 2).numpy()
            self.train_loss_sum += float(loss.detach()) * n
            self.train_sample_count += n
        return (loss, output) if return_outputs else loss

    def evaluation_loop(self, *args, **kwargs):
        sync(self.args.device)
        start = time.perf_counter()
        result = super().evaluation_loop(*args, **kwargs)
        sync(self.args.device)
        self.validation_seconds = time.perf_counter() - start
        return result


def train_distilbert(root, run, corpus, device, resume=False, smoke=False, config=None):
    """Mỗi độ dài chạy một Trainer độc lập từ cùng encoder và head khởi tạo."""
    config = experiment_config(config or run, smoke)
    length = config['max_length']
    recorder = RunRecorder(run, config, root / 'reports', data=corpus.fingerprint,
                           resume=resume, source_path=__file__)
    history = recorder.history
    if history['status'] in ['completed', 'early_stopped']:
        return history
    checkpoint = history.get('last_checkpoint') if resume else None
    if checkpoint:
        saved = torch.load(Path(checkpoint) / 'lab_state.pt',
                           map_location='cpu', weights_only=False)
        history = saved['history']
        recorder.history = history
    history['status'] = 'running'
    seed_all(config['seed'])
    tokenizer = hf_tokenizer()
    model = hf_classifier()
    init_hash = tensor_hash(model)
    history['initial_state_sha256'] = init_hash
    peer = 'distilbert_512' if length == 256 else 'distilbert_256'
    peer_path = root / 'reports' / peer / 'history.json'
    if peer_path.exists() and read_json(peer_path).get('initial_state_sha256') != init_hash:
        raise ValueError('256/512 initial weights differ')
    history['n_params'] = sum(p.numel() for p in model.parameters())
    recorder.save()
    train_idx = corpus.splits['train'][:64] if smoke else corpus.splits['train']
    val_idx = corpus.splits['validation'][:32] if smoke else corpus.splits['validation']
    train_data = WordPieceDataset(corpus, train_idx, tokenizer, length)
    val_data = WordPieceDataset(corpus, val_idx, tokenizer, length)
    callback = DistilBERTTrainingCallback(recorder, device)
    if checkpoint:
        callback.bad_epochs = saved['bad']
        callback.best_val_loss = saved['es_loss']
    args = TrainingArguments(
        output_dir=str(root / 'checkpoints' / run), num_train_epochs=config['epochs'],
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=config['eval_batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation'],
        learning_rate=config['learning_rate'], weight_decay=config['weight_decay'],
        warmup_steps=config['warmup_steps'], lr_scheduler_type='linear',
        max_grad_norm=DISTILBERT_GRAD_NORM, optim='adamw_torch',
        eval_strategy='epoch', save_strategy='epoch',
        logging_strategy='steps', logging_steps=LOG_EVERY,
        load_best_model_at_end=True, metric_for_best_model='accuracy',
        greater_is_better=True, save_total_limit=2,
        seed=config['seed'], data_seed=config['seed'], fp16=device.type == 'cuda',
        use_cpu=device.type == 'cpu', dataloader_num_workers=NUM_WORKERS,
        report_to=[], disable_tqdm=True, save_safetensors=True,
    )

    def compute_metrics(pred):
        logits, y = pred
        prob = torch.tensor(logits).float().softmax(-1).numpy()
        result = classification(y, prob)
        result.pop('loss')
        return result
    trainer = SentimentTrainer(model=model, args=args, train_dataset=train_data, eval_dataset=val_data, processing_class=tokenizer,
                               compute_metrics=compute_metrics, callbacks=[callback])
    callback.trainer = trainer
    try:
        trainer.train(resume_from_checkpoint=checkpoint)
        history['best_checkpoint'] = trainer.state.best_model_checkpoint
        history['best_checkpoint_sha256'] = file_hash(
            Path(history['best_checkpoint']) / 'model.safetensors')
        recorder.finish()
    except BaseException as exc:
        history.update(status='interrupted' if isinstance(
            exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        raise
    finally:
        callback.writer.close()
        recorder.save()
        recorder.write_report()
    return history


def select_best(root):
    """Chỉ khóa lựa chọn khi đủ ba classifier đã hoàn tất hợp lệ."""
    paths = [root / 'reports' / run / 'history.json' for run in RUNS]
    if not all(path.exists() for path in paths):
        return
    histories = [read_json(path) for path in paths]
    if not all(history['status'] in ['completed', 'early_stopped'] and history['best']
               for history in histories):
        return
    rows = []
    for history in histories:
        metrics = history['best']['validation']
        rows.append(dict(
            run_id=history['run_id'], max_length=history['config'].get('max_length'),
            accuracy=metrics['accuracy'], f1_macro=metrics['f1_macro'], loss=metrics['loss'],
            checkpoint=history['best_checkpoint'],
            checkpoint_sha256=history['best_checkpoint_sha256'],
        ))
    save_csv(root / 'reports/best_models.csv', rows)

    def rank(history):
        metrics = history['best']['validation']
        return -metrics['accuracy'], -metrics['f1_macro'], metrics['loss'], history['run_id']

    winner = min(histories, key=rank)
    save_json(root / 'reports/selection.json', dict(
        status='complete', candidate_run_ids=list(RUNS), run_id=winner['run_id'],
        architecture=winner['config']['family'], config=winner['config'], data=winner['data'],
        best_epoch=winner['best']['epoch'], metrics=winner['best']['validation'],
        checkpoint=winner['best_checkpoint'], checkpoint_sha256=winner['best_checkpoint_sha256'],
        is_smoke=winner['config']['is_smoke'],
    ))


def experiment_parameter(config, corpus, device, output_root, *, resume=False, smoke=False):
    """Một run như form LAB1; native pipeline riêng được dispatch theo family."""
    if config['family'] == 'ulmfit':
        return train_ulmfit(output_root, corpus, device, resume=resume, smoke=smoke, config=config)
    return train_distilbert(output_root, config['name'], corpus, device,
                            resume=resume, smoke=smoke, config=config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', choices=[*RUNS, 'all'], default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    root = (args.output_root or (BASE / 'smoke' if args.smoke else OUTPUT_ROOT)).resolve()
    corpus = Corpus()
    device = None
    for config in CONFIG_PARAMETER:
        if args.run != 'all' and config['name'] != args.run:
            continue
        history_path = root / 'reports' / config['name'] / 'history.json'
        if history_path.exists():
            history = read_json(history_path)
            if (history['config'] != experiment_config(config, args.smoke)
                    or history['data'] != corpus.fingerprint):
                raise ValueError(f'{history_path}: config/split differs; choose another --output-root')
            if history['status'] in ['completed', 'early_stopped']:
                checkpoint = history.get('best_checkpoint')
                if not checkpoint or not Path(checkpoint).exists():
                    raise FileNotFoundError(f'{history_path}: best checkpoint missing')
                print(f"{config['name']}: already {history['status']}; skipping training.", flush=True)
                continue
        if device is None:
            device = device_for(args.device)
        experiment_parameter(config, corpus, device, root, resume=args.resume, smoke=args.smoke)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        select_best(root)
    print(f'Report: {root / "reports/report_all_models.html"}', flush=True)


if __name__ == '__main__':
    main()
