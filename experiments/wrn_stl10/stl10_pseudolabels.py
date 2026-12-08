"""STL10: controlled pseudo-label amount experiment, trained from scratch.

Standalone core embedded in stl10_pseudolabels_colab.ipynb.
WRN layout follows the colleagues' fixmatch.py (stride-2 stem, LeakyReLU).
This experiment uses a FIXED teacher and hard pseudo-labels, not online FixMatch.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

CLASSES = ['airplane', 'bird', 'car', 'cat', 'deer',
           'dog', 'horse', 'monkey', 'ship', 'truck']
MEAN = (0.4467, 0.4398, 0.4066)
STD = (0.2603, 0.2566, 0.2713)


@dataclass
class Config:
    labels_per_class: int = 40
    val_per_class: int = 100
    pseudo_counts: tuple = (0, 150, 300, 600, 1200, 2500)
    seeds: tuple = (0,)
    split_seed: int = 2026
    baseline_epochs: int = 30
    finetune_epochs: int = 10
    steps_per_epoch: int = 64
    batch_size: int = 32
    pseudo_batch_size: int = 32
    eval_batch_size: int = 256
    baseline_lr: float = 0.03
    finetune_lr: float = 0.003
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lambda_pseudo: float = 1.0
    workers: int = 2
    amp: bool = True

    def validate(self):
        if not 1 <= self.val_per_class < 500:
            raise ValueError('val_per_class must be between 1 and 499.')
        if not 1 <= self.labels_per_class <= 500 - self.val_per_class:
            raise ValueError('Labelled examples must fit outside validation.')
        counts = list(self.pseudo_counts)
        if not counts or counts != sorted(set(counts)) or counts[0] != 0:
            raise ValueError('pseudo_counts must be sorted, unique, and include 0.')
        if any(n < 0 or n > 2500 or n % 10 for n in counts):
            raise ValueError('Counts must be multiples of 10, at most 2500 (50% of 5000).')
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError('Provide distinct seeds.')
        for name in ('baseline_epochs', 'finetune_epochs', 'steps_per_epoch',
                     'batch_size', 'pseudo_batch_size', 'eval_batch_size'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive.')
        if self.workers < 0 or min(self.baseline_lr, self.finetune_lr) <= 0:
            raise ValueError('Invalid workers or learning rate.')
        if self.lambda_pseudo < 0:
            raise ValueError('lambda_pseudo must be nonnegative.')


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = None if cin == cout else nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        activated = F.leaky_relu(self.bn1(x), 0.1)
        residual = x if self.shortcut is None else self.shortcut(activated)
        out = self.conv1(activated)
        return self.conv2(F.leaky_relu(self.bn2(out), 0.1)) + residual


class WideResNet(nn.Module):
    """WRN-28-2, 1,467,610 trainable parameters including a 10-class head."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, 2, 1, bias=False)
        blocks = []
        for cin, cout, stride in [(16, 32, 1), (32, 64, 2), (64, 128, 2)]:
            blocks.extend(BasicBlock(cin if i == 0 else cout, cout, stride if i == 0 else 1)
                          for i in range(4))
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(128)
        self.fc = nn.Linear(128, 10)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = F.leaky_relu(self.bn(self.blocks(self.stem(x))), 0.1)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_torch(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def save_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_checkpoint(path):
    # Only load checkpoints created by this notebook in your own experiment folder.
    return torch.load(path, map_location='cpu', weights_only=False)


def make_transforms():
    evaluation = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    training = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(96, padding=12, padding_mode='reflect'),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    return training, evaluation


class BinaryImages(Dataset):
    """Lazy STL binary reader: avoids putting all 100k images in RAM."""
    def __init__(self, path, indices, targets, transform):
        self.path = str(path)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.int64)
        if len(self.indices) != len(self.targets):
            raise ValueError('Each image must have a target (or -1 for unknown).')
        self.transform = transform
        self._raw = None

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_raw'] = None
        return state

    def __getitem__(self, position):
        if self._raw is None:
            self._raw = np.memmap(self.path, mode='r', dtype=np.uint8).reshape(-1, 3, 96, 96)
        # STL stores each channel in column-major order: [C,W,H] -> [H,W,C].
        image = Image.fromarray(self._raw[self.indices[position]].transpose(2, 1, 0).copy())
        return self.transform(image), int(self.targets[position])


def prepare_data(data_root):
    data_root = Path(data_root)
    # torchvision verifies the archive checksums and extracts all three splits.
    downloaded = datasets.STL10(str(data_root), split='train', download=True)
    y = np.asarray(downloaded.labels, dtype=np.int64)
    del downloaded
    binary = data_root / 'stl10_binary'
    paths = {s: binary / f'{s}_X.bin' for s in ('train', 'test', 'unlabeled')}
    for split, n in [('train', 5000), ('test', 8000), ('unlabeled', 100000)]:
        if paths[split].stat().st_size != n * 3 * 96 * 96:
            raise ValueError(f'Invalid {split} file size.')
    y_test = np.fromfile(binary / 'test_y.bin', dtype=np.uint8).astype(np.int64) - 1
    return paths, y, y_test


def make_split(y, cfg, seed):
    val, pool, labelled = [], [], []
    val_rng = np.random.default_rng(cfg.split_seed)
    label_rng = np.random.default_rng(seed + 1000)
    for c in range(10):
        indices = val_rng.permutation(np.flatnonzero(y == c))
        val.extend(indices[:cfg.val_per_class].tolist())
        remaining = indices[cfg.val_per_class:]
        pool.extend(remaining.tolist())
        labelled.extend(label_rng.choice(remaining, cfg.labels_per_class, replace=False).tolist())
    assert not set(val).intersection(labelled)
    return dict(val=sorted(val), pool=sorted(pool), labelled=sorted(labelled))


def evaluation_loader(dataset, cfg):
    return DataLoader(dataset, batch_size=cfg.eval_batch_size, shuffle=False,
                      num_workers=cfg.workers, pin_memory=torch.cuda.is_available())


def epoch_loader(dataset, batch_size, cfg, epoch_seed):
    # Exactly the same number of updates at every pseudo-label budget.
    # Replacement sampling also handles a 150-image pseudo-labelled dataset.
    sampler = RandomSampler(dataset, replacement=True,
                            num_samples=cfg.steps_per_epoch * batch_size,
                            generator=torch.Generator().manual_seed(epoch_seed))
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      num_workers=cfg.workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(epoch_seed + 1))


@torch.inference_mode()
def evaluate(model, loader, device, return_predictions=False):
    model.eval()
    correct, count, loss = 0, 0, 0.0
    probabilities, labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss += F.cross_entropy(logits, y, reduction='sum').item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
        if return_predictions:
            probabilities.append(logits.softmax(1).cpu().numpy())
            labels.append(y.cpu().numpy())
    if not count:
        raise ValueError('Empty evaluation dataset.')
    result = dict(acc=correct / count, loss=loss / count)
    if return_predictions:
        return result, np.concatenate(probabilities), np.concatenate(labels)
    return result


def train_stage(cfg, seed, stage_dir, labelled_ds, val_ds, device,
                initial_checkpoint=None, pseudo_ds=None, model_factory=WideResNet,
                stop_after_epoch=None):
    """Resume at the last COMPLETED epoch (optimizer/scheduler/AMP included).

    Epoch seeds reconstruct sampling and augmentation after a disconnect. A partial
    epoch is repeated. All branches reset the optimizer and share the teacher weights.
    stop_after_epoch is for interruption tests; configured schedule stays unchanged.
    """
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    baseline = initial_checkpoint is None
    epochs = cfg.baseline_epochs if baseline else cfg.finetune_epochs
    lr = cfg.baseline_lr if baseline else cfg.finetune_lr
    seed_everything(seed)
    model = model_factory().to(device)
    if initial_checkpoint is not None:
        model.load_state_dict(load_checkpoint(initial_checkpoint)['model'])
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.momentum,
                               nesterov=True, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp_enabled = cfg.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    val_loader = evaluation_loader(val_ds, cfg)
    history, completed, best_acc, best_epoch = [], 0, -1.0, 0
    best_model = None
    last_path = stage_dir / 'last.pt'

    if last_path.exists():
        checkpoint = load_checkpoint(last_path)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        history, completed = checkpoint['history'], checkpoint['epoch']
        best_acc, best_epoch = checkpoint['best_acc'], checkpoint['best_epoch']
        best_model = checkpoint['best_model']
        # Recreate derived files from last.pt after a partial write/disconnect.
        atomic_torch(stage_dir / 'best.pt', dict(model=best_model, epoch=best_epoch, val_acc=best_acc))
        save_csv(stage_dir / 'history.csv', history)
    else:
        initial_val = evaluate(model, val_loader, device)
        best_acc = initial_val['acc']
        best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        atomic_torch(stage_dir / 'best.pt', dict(model=best_model, epoch=0, val_acc=best_acc))

    if completed >= epochs:
        return dict(best_val_acc=best_acc, best_epoch=best_epoch, epochs=completed,
                    train_seconds=sum(r['seconds'] for r in history))

    writer = SummaryWriter(str(stage_dir / 'tensorboard'), purge_step=completed + 1)
    writer.add_text('config', json.dumps(asdict(cfg), indent=2), 0)
    if completed == 0:
        writer.add_scalar('val/accuracy', best_acc, 0)
    try:
        for epoch in range(completed + 1, epochs + 1):
            start = time.perf_counter()
            # Also resets CPU augmentation RNG when workers=0.
            epoch_seed = seed * 100000 + epoch + (0 if baseline else 10000)
            seed_everything(epoch_seed)
            labelled_loader = epoch_loader(labelled_ds, cfg.batch_size, cfg, epoch_seed)
            pseudo_loader = (epoch_loader(pseudo_ds, cfg.pseudo_batch_size, cfg, epoch_seed + 50000)
                             if pseudo_ds is not None and len(pseudo_ds) else None)
            pseudo_iter = iter(pseudo_loader) if pseudo_loader is not None else None
            model.train()
            sum_l, sum_p, correct_l, seen_l = 0.0, 0.0, 0, 0
            current_lr = optimizer.param_groups[0]['lr']
            for x_l, y_l in labelled_loader:
                x_l, y_l = x_l.to(device), y_l.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    if pseudo_iter is not None:
                        x_p, y_p = next(pseudo_iter)
                        x_p, y_p = x_p.to(device), y_p.to(device)
                        logits = model(torch.cat([x_l, x_p]))
                        logits_l, logits_p = logits.split([len(x_l), len(x_p)])
                        loss_p = F.cross_entropy(logits_p, y_p)
                    else:
                        logits_l = model(x_l)
                        loss_p = logits_l.new_zeros(())
                    loss_l = F.cross_entropy(logits_l, y_l)
                    loss = loss_l + cfg.lambda_pseudo * loss_p
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss at epoch {epoch}.')
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                sum_l += loss_l.item()
                sum_p += loss_p.item()
                correct_l += (logits_l.argmax(1) == y_l).sum().item()
                seen_l += len(y_l)
            scheduler.step()
            val = evaluate(model, val_loader, device)
            if val['acc'] > best_acc:
                best_acc, best_epoch = val['acc'], epoch
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            row = dict(epoch=epoch, lr=current_lr,
                       train_loss=sum_l / cfg.steps_per_epoch,
                       pseudo_loss=sum_p / cfg.steps_per_epoch,
                       train_acc=correct_l / seen_l, val_acc=val['acc'], val_loss=val['loss'],
                       best_val_acc=best_acc, seconds=time.perf_counter() - start)
            history.append(row)
            # last.pt is the authoritative transaction: history + best + optimizer.
            atomic_torch(last_path, dict(
                model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                epoch=epoch, history=history, best_model=best_model,
                best_acc=best_acc, best_epoch=best_epoch,
                config=asdict(cfg), seed=seed,
            ))
            atomic_torch(stage_dir / 'best.pt', dict(model=best_model, epoch=best_epoch, val_acc=best_acc))
            save_csv(stage_dir / 'history.csv', history)
            for tag, key in [('train/loss_labelled', 'train_loss'), ('train/loss_pseudo', 'pseudo_loss'),
                             ('train/accuracy_labelled', 'train_acc'), ('val/accuracy', 'val_acc'),
                             ('val/loss', 'val_loss'), ('optimizer/lr', 'lr'), ('time/epoch_seconds', 'seconds')]:
                writer.add_scalar(tag, row[key], epoch)
            writer.flush()
            print(f'{stage_dir.name}: epoch {epoch}/{epochs}, val={val["acc"]:.3f}, '
                  f'best={best_acc:.3f}, {row["seconds"]:.1f}s', flush=True)
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                break
    finally:
        writer.close()
    return dict(best_val_acc=best_acc, best_epoch=best_epoch, epochs=history[-1]['epoch'],
                train_seconds=sum(r['seconds'] for r in history))


@torch.inference_mode()
def predict_unlabeled(checkpoint, dataset, cfg, device, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        with np.load(output_path) as saved:
            return saved['pseudo'].copy(), saved['confidence'].copy()
    model = WideResNet().to(device)
    model.load_state_dict(load_checkpoint(checkpoint)['model'])
    model.eval()
    pseudo, confidence = [], []
    loader = evaluation_loader(dataset, cfg)
    for i, (x, _) in enumerate(loader):
        probabilities = model(x.to(device)).softmax(1)
        conf, pred = probabilities.max(1)
        pseudo.append(pred.cpu().numpy())
        confidence.append(conf.cpu().numpy())
        if i % 50 == 0:
            print(f'Teacher inference: {i + 1}/{len(loader)} batches', flush=True)
    pseudo, confidence = np.concatenate(pseudo), np.concatenate(confidence)
    tmp = output_path.with_name(output_path.name + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, pseudo=pseudo, confidence=confidence)
    os.replace(tmp, output_path)
    return pseudo, confidence


def select_pseudo(pseudo, confidence, n):
    """Nested deterministic top-k per predicted class; no confidence threshold.

    Reject undersupplied classes rather than silently changing the experimental budget.
    True classes of official unlabeled data are unknown.
    """
    if n < 0 or n % 10:
        raise ValueError('n must be a nonnegative multiple of 10.')
    selected = []
    for c in range(10):
        candidates = np.flatnonzero(pseudo == c)
        k = n // 10
        if len(candidates) < k:
            raise ValueError(f'Class {CLASSES[c]} has only {len(candidates)} predictions; '
                             f'need {k}. Improve the teacher or lower the budget in a new run.')
        order = np.argsort(-confidence[candidates], kind='stable')
        selected.extend(candidates[order[:k]].tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def create_experiment(cfg, drive_root):
    import platform
    import torchvision
    cfg.validate()
    source = Path(__file__).read_text(encoding='utf-8')
    signature = dict(config=asdict(cfg), code_sha256=hashlib.sha256(source.encode()).hexdigest())
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(drive_root) / f'wrn_pseudo_amount_{digest}'
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'config.json', signature)
    (root / 'stl10_pseudolabels.py').write_text(source, encoding='utf-8')
    environment = dict(python=platform.python_version(), torch=torch.__version__,
                       torchvision=torchvision.__version__, numpy=np.__version__,
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    env_path = root / 'environment.json'
    if not env_path.exists():
        atomic_json(env_path, environment)
    elif json.loads(env_path.read_text(encoding='utf-8')) != environment:
        raise RuntimeError('Runtime versions or GPU changed. Use a new experiment folder '
                           'to avoid mixing environments in a resumed run.')
    journal = root / 'journal.md'
    if not journal.exists():
        journal.write_text(
            '# Гіпотеза: кількість псевдоміток\n\n'
            'Записано до запуску. Очікуємо: невелика кількість впевнених псевдоміток '
            'може покращити результат; зі збільшенням кількості відбір стає менш строгим, '
            'і помилкові мітки можуть зменшити користь. Конкурентна гіпотеза: '
            'додаткова різноманітність зображень переважить шум.\n\n'
            f'WideResNet-28-2 з нуля; {cfg.labels_per_class} справжніх міток на клас. '
            'Один teacher-checkpoint, обраний лише за validation; псевдомітки фіксовані. '
            f'Бюджети: {list(cfg.pseudo_counts)}; рівна квота за передбаченим класом. '
            'Кожна гілка стартує з teacher, має однакові кроки, LR та вагу pseudo-loss. '
            '0 — контроль додаткового донавчання. Це одна серія експериментів.\n\n'
            'Порівнюємо test accuracy checkpoint, обраного на validation, '
            'з початковим teacher та контролем 0. Також логуємо validation curves, '
            'впевненість відбору, час, кількість міток і приклади. '
            'У official unlabeled немає справжніх міток: pseudo accuracy невідома.\n\n'
            'Обмеження: зміна кількості також змінює середню якість псевдоміток; '
            'один seed — попередній результат. Для висновків повторити на кількох seeds. '
            'Порівняння рахує однакові optimizer updates, не однаковий GPU-час. '
            f'Validation використовує додаткові {cfg.val_per_class * 10} справжніх міток.\n\n'
            '## Result\nЗаповнити після запуску з summary.csv.\n\n'
            '## Conclusion\nЗаповнити після аналізу результатів.\n', encoding='utf-8')
    print(f'Experiment folder: {root}')
    return root


def validate_experiment(cfg, root):
    manifest = json.loads((Path(root) / 'config.json').read_text(encoding='utf-8'))
    normalized = json.loads(json.dumps(asdict(cfg)))
    # read_text() normalizes newlines, as does create_experiment().
    source_hash = hashlib.sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest()
    if manifest['config'] != normalized or manifest['code_sha256'] != source_hash:
        raise RuntimeError('Config or code changed. Rerun create_experiment() for a new folder.')


def run_experiment(cfg, experiment_root, data_root, allow_cpu=False):
    cfg.validate()
    validate_experiment(cfg, experiment_root)
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError('Choose a GPU runtime in Colab before starting training.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths, y, _ = prepare_data(data_root)
    train_tf, eval_tf = make_transforms()
    root = Path(experiment_root)
    summary = []
    for seed in cfg.seeds:
        seed_root = root / f'seed_{seed}'
        seed_root.mkdir(exist_ok=True)
        split = make_split(y, cfg, seed)
        atomic_json(seed_root / 'splits.json', split)
        labelled = np.asarray(split['labelled'])
        val = np.asarray(split['val'])
        labelled_ds = BinaryImages(paths['train'], labelled, y[labelled], train_tf)
        val_ds = BinaryImages(paths['train'], val, y[val], eval_tf)
        base_dir = seed_root / 'baseline'
        metrics = train_stage(cfg, seed, base_dir, labelled_ds, val_ds, device)
        base_row = dict(seed=seed, stage='baseline', n_pseudo=0,
                        mean_confidence=None, min_confidence=None, **metrics)
        summary.append(base_row)
        save_csv(root / 'validation_summary.csv', summary)
        teacher = base_dir / 'best.pt'
        u_ds = BinaryImages(paths['unlabeled'], np.arange(100000), np.full(100000, -1), eval_tf)
        pseudo, confidence = predict_unlabeled(teacher, u_ds, cfg, device,
                                              seed_root / 'teacher_predictions.npz')
        # Validate every requested budget before launching the comparison branches.
        selections = {n: select_pseudo(pseudo, confidence, n) for n in cfg.pseudo_counts}
        for n, selected in selections.items():
            stage_dir = seed_root / f'pseudo_{n:05d}'
            stage_dir.mkdir(exist_ok=True)
            selection = dict(n_requested=n, n_selected=len(selected),
                             predicted_class_counts=np.bincount(pseudo[selected], minlength=10).tolist(),
                             mean_confidence=float(confidence[selected].mean()) if n else None,
                             min_confidence=float(confidence[selected].min()) if n else None,
                             teacher=str(teacher.relative_to(root)))
            atomic_json(stage_dir / 'selection.json', selection)
            if n:
                save_csv(stage_dir / 'pseudo_labels.csv', [
                    dict(unlabeled_index=int(i), pseudo_label=int(pseudo[i]),
                         class_name=CLASSES[pseudo[i]], confidence=float(confidence[i]))
                    for i in selected])
            pseudo_ds = (BinaryImages(paths['unlabeled'], selected, pseudo[selected], train_tf)
                         if n else None)
            metrics = train_stage(cfg, seed, stage_dir, labelled_ds, val_ds, device,
                                  initial_checkpoint=teacher, pseudo_ds=pseudo_ds)
            with SummaryWriter(str(stage_dir / 'tensorboard')) as writer:
                writer.add_scalar('selection/count', n, 0)
                if n:
                    writer.add_scalar('selection/mean_confidence', selection['mean_confidence'], 0)
                    writer.add_histogram('selection/confidence', confidence[selected], 0)
            summary.append(dict(seed=seed, stage='finetune', n_pseudo=n,
                                mean_confidence=selection['mean_confidence'],
                                min_confidence=selection['min_confidence'], **metrics))
            save_csv(root / 'validation_summary.csv', summary)
    atomic_json(root / 'training_complete.json', dict(config=asdict(cfg), stages=len(summary)))
    return summary


def final_evaluation(cfg, experiment_root, data_root):
    """Evaluate the fixed list of best-validation checkpoints after ALL training."""
    root = Path(experiment_root)
    if not (root / 'training_complete.json').exists():
        raise RuntimeError('Finish all training branches before looking at test metrics.')
    validate_experiment(cfg, root)
    paths, _, y_test = prepare_data(data_root)
    _, eval_tf = make_transforms()
    ds = BinaryImages(paths['test'], np.arange(len(y_test)), y_test, eval_tf)
    loader = evaluation_loader(ds, cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    with (root / 'validation_summary.csv').open(encoding='utf-8', newline='') as stream:
        validation_rows = list(csv.DictReader(stream))
    for row in validation_rows:
        seed, n = int(row['seed']), int(row['n_pseudo'])
        directory = root / f'seed_{seed}' / ('baseline' if row['stage'] == 'baseline' else f'pseudo_{n:05d}')
        metric_path = directory / 'test_metrics.json'
        if metric_path.exists():
            test_metrics = json.loads(metric_path.read_text(encoding='utf-8'))
        else:
            model = WideResNet().to(device)
            model.load_state_dict(load_checkpoint(directory / 'best.pt')['model'])
            metrics, proba, truth = evaluate(model, loader, device, return_predictions=True)
            predictions = proba.argmax(1)
            test_metrics = dict(test_acc=metrics['acc'], test_loss=metrics['loss'])
            test_metrics.update({f'test_acc_{name}': float((predictions[truth == c] == c).mean())
                                 for c, name in enumerate(CLASSES)})
            np.savez_compressed(directory / 'test_predictions.npz', probabilities=proba, labels=truth)
            atomic_json(metric_path, test_metrics)
        rows.append({**row, **test_metrics})
        with SummaryWriter(str(directory / 'tensorboard')) as writer:
            writer.add_scalar('test/accuracy_final', test_metrics['test_acc'], int(row['best_epoch']))
    for seed in cfg.seeds:
        baseline = next(r['test_acc'] for r in rows if int(r['seed']) == seed and r['stage'] == 'baseline')
        control = next(r['test_acc'] for r in rows if int(r['seed']) == seed and r['stage'] == 'finetune'
                       and int(r['n_pseudo']) == 0)
        for row in rows:
            if int(row['seed']) == seed:
                row['gain_vs_baseline_pp'] = 100 * (row['test_acc'] - baseline)
                row['gain_vs_control_pp'] = 100 * (row['test_acc'] - control)
    save_csv(root / 'summary.csv', rows)
    return rows
