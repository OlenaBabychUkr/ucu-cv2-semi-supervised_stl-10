"""FixMatch, VAT, ICT, FGSM and their joint objective on a shared scratch WRN baseline.
Canonical core: VAT batch statistics, AT dual selection, ICT diagnostics, component logs.
"""
from __future__ import annotations


import csv
import copy


import hashlib


import json


import os


import random
import shutil


import time
import math
from contextlib import contextmanager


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
    method: str = 'vat'  # 'combined' trains all four objectives in one student.
    labels_per_class: int = 40
    val_per_class: int = 100
    unlabeled_counts: tuple = (2500,)
    seeds: tuple = (0,)
    split_seed: int = 2026
    baseline_epochs: int = 100
    finetune_epochs: int = 100
    steps_per_epoch: int = 64
    batch_size: int = 32
    unlabeled_batch_size: int = 32
    eval_batch_size: int = 256
    baseline_lr: float = 0.03
    finetune_lr: float = 0.003
    warmup_epochs: int = 5
    warmup_start_factor: float = 0.1
    plateau_patience: int = 10
    plateau_factor: float = 0.5
    min_lr: float = 1e-5
    momentum: float = 0.9
    weight_decay: float = 5e-4
    workers: int = 2
    amp: bool = True
    threshold: float = 0.95
    lambda_u: float = 1.0
    vat_epsilon: float = 2.0  # Per-image L2 in NORMALIZED input units.
    vat_xi: float = 1e-3
    vat_power_iterations: int = 1
    vat_weight: float = 1.0
    ict_alpha: float = 0.75
    ict_weight: float = 10.0  # MSE is averaged across samples AND classes.
    ict_ema_decay: float = 0.99
    ict_rampup_epochs: int = 5
    adversarial_epsilon: float = 4 / 255  # L-infinity in RAW [0,1] pixels.
    adversarial_weight: float = 0.5  # (1-w)*clean CE + w*adversarial CE.
    evaluate_fgsm: bool = True

    def validate(self):
        if self.method not in ('vat', 'ict', 'adversarial', 'fixmatch', 'combined'):
            raise ValueError('Choose vat, ict, adversarial, fixmatch or combined.')
        if not 0 <= self.threshold <= 1 or self.lambda_u < 0:
            raise ValueError('Invalid FixMatch threshold or loss weight.')
        if not 1 <= self.val_per_class < 500 or not 1 <= self.labels_per_class <= 500-self.val_per_class:
            raise ValueError('Labelled and validation subsets must fit in train.')
        counts = list(self.unlabeled_counts)
        if self.method != 'adversarial' and not counts:
            raise ValueError('Provide positive U budgets.')
        if counts != sorted(set(counts)) or any(not isinstance(n, int) or not 1 <= n <= 2500 for n in counts):
            raise ValueError('U budgets must be unique increasing integers, 1..2500.')
        if self.method == 'adversarial' and counts:
            raise ValueError('Adversarial Training uses labels only; set unlabeled_counts=().')
        if self.method == 'combined' and (min(counts) < 2 or self.unlabeled_batch_size < 2):
            raise ValueError('Combined ICT requires at least two U images and batch size >= 2.')
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError('Provide distinct seeds.')
        for key in ('baseline_epochs', 'finetune_epochs', 'steps_per_epoch', 'batch_size',
                    'unlabeled_batch_size', 'eval_batch_size', 'vat_power_iterations'):
            if getattr(self, key) < 1:
                raise ValueError(f'{key} must be positive.')
        if self.workers < 0 or min(self.baseline_lr, self.finetune_lr, self.vat_xi, self.ict_alpha) <= 0:
            raise ValueError('Invalid workers, learning rates, xi or alpha.')
        if min(self.vat_epsilon, self.vat_weight, self.ict_weight, self.ict_rampup_epochs) < 0:
            raise ValueError('Regularization parameters must be nonnegative.')
        if not 0 <= self.ict_ema_decay < 1 or not 0 <= self.adversarial_weight <= 1:
            raise ValueError('Invalid EMA decay or adversarial mixture weight.')
        if not 0 <= self.adversarial_epsilon <= 1:
            raise ValueError('FGSM epsilon is measured in raw [0,1] pixel units.')

        if not 0 <= self.warmup_epochs <= min(self.baseline_epochs, self.finetune_epochs):
            raise ValueError('warmup_epochs must fit in each training stage.')
        if not 0 < self.warmup_start_factor <= 1:
            raise ValueError('warmup_start_factor must be in (0, 1].')
        if self.plateau_patience < 0 or not 0 < self.plateau_factor < 1:
            raise ValueError('Invalid plateau settings.')
        if not 0 < self.min_lr <= min(self.baseline_lr, self.finetune_lr):
            raise ValueError('min_lr must be positive and no greater than peak LR.')


def identity_config(cfg):
    """The finetuning target can grow without resetting training or its scheduler."""
    values = asdict(cfg)
    values.pop('finetune_epochs')
    return values


def warmup_lr(cfg, peak_lr, completed_updates):
    """LR for the next update, from 10% to 100% over the warm-up steps."""
    total = cfg.warmup_epochs * cfg.steps_per_epoch
    if total <= 1:
        return peak_lr
    progress = min(1.0, completed_updates / max(1, total - 1))
    return peak_lr * (cfg.warmup_start_factor + (1 - cfg.warmup_start_factor) * progress)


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


def make_model(pretrained=False):
    if pretrained:
        raise ValueError('This experiment trains WideResNet from scratch.')
    return WideResNet()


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
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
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


def strong_transform():
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(96, padding=12, padding_mode='reflect'),
        transforms.RandAugment(num_ops=2, magnitude=10),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.25), ratio=(0.3, 3.3), value=0.0),
    ])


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

    def image_at(self, position):
        if self._raw is None:
            self._raw = np.memmap(self.path, mode='r', dtype=np.uint8).reshape(-1, 3, 96, 96)
        # STL stores each channel in column-major order: [C,W,H] -> [H,W,C].
        return Image.fromarray(self._raw[self.indices[position]].transpose(2, 1, 0).copy())

    def __getitem__(self, position):
        return self.transform(self.image_at(position)), int(self.targets[position])


class UnlabeledViews(BinaryImages):
    """Two independently augmented views of ONE image; no stored class target."""
    def __init__(self, path, indices, weak, strong):
        super().__init__(path, indices, np.full(len(indices), -1), weak)
        self.strong = strong

    def __getitem__(self, position):
        image = self.image_at(position)
        return self.transform(image.copy()), self.strong(image.copy()), int(position)


def fixmatch_loss(logits_weak, logits_strong, threshold):
    # Stop-gradient on weak predictions. Average over ALL U, including rejected
    # examples with zero loss, as in FixMatch; do not divide by mask.sum().
    with torch.no_grad():
        confidence, targets = logits_weak.detach().float().softmax(1).max(1)
        mask = confidence >= threshold
    loss = (F.cross_entropy(logits_strong.float(), targets, reduction='none') * mask.float()).mean()
    return loss, mask, confidence, targets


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
    # Same update count at every U budget. Sampling with replacement supports
    # pools smaller than one epoch's total number of sampled examples.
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
    class_counts = np.zeros(10, dtype=np.int64)
    entropy_sum = 0.0
    probabilities, labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        p = logits.float().softmax(1)
        predicted = logits.argmax(1)
        class_counts += np.bincount(predicted.cpu().numpy(), minlength=10)
        entropy_sum += (-(p * p.clamp_min(1e-12).log()).sum(1)).sum().item()
        loss += F.cross_entropy(logits, y, reduction='sum').item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
        if return_predictions:
            probabilities.append(p.cpu().numpy())
            labels.append(y.cpu().numpy())
    if not count:
        raise ValueError('Empty evaluation dataset.')
    result = dict(acc=correct / count, loss=loss / count,
                  predicted_classes=int(np.count_nonzero(class_counts)),
                  dominant_class_fraction=float(class_counts.max() / count),
                  prediction_entropy=entropy_sum / count, class_counts=class_counts.tolist())
    if return_predictions:
        return result, np.concatenate(probabilities), np.concatenate(labels)
    return result


def select_unlabeled_pools(total, counts, seed):
    """Random nested pools, independent of model predictions and unknown classes."""
    if not counts or min(counts) < 0 or max(counts) > total:
        raise ValueError('Requested pool size exceeds available images.')
    ordering = np.random.default_rng(seed + 5000).permutation(total)
    return {n: np.sort(ordering[:n]) for n in counts}


@contextmanager
def evaluation_mode(model):
    """Freeze dropout/BN statistics while retaining gradients w.r.t. inputs/weights."""
    states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in states:
            module.training = training


def normalize_l2(tensor):
    norm = tensor.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
    return tensor / norm.clamp_min(1e-12)


@contextmanager
def vat_batch_statistics(model):
    """Use batch statistics for every VAT forward without changing running buffers.

    eval() alone would use stored running statistics, unlike the supervised
    training forward. Explicit BN train mode + track_running_stats=False uses
    current batch statistics but updates neither running mean/var nor counters.
    Other layers are deterministic here; all original flags restore on exit.
    """
    states = [(module, module.training) for module in model.modules()]
    batch_norms = [(module, module.track_running_stats) for module in model.modules()
                   if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    try:
        model.eval()
        for module, _ in batch_norms:
            module.train(True)
            module.track_running_stats = False
        yield
    finally:
        for module, tracking in batch_norms:
            module.track_running_stats = tracking
        for module, training in states:
            module.training = training


def vat_loss(model, x, epsilon=2.0, xi=1e-3, power_iterations=1):
    """KL(p(x).detach() || p(x+r_adv)); VAT directions do not accumulate parameter grads.

    L2 epsilon refers to normalized inputs, not to raw pixels. No pixel clipping:
    this regularizes the classifier locally in its input space. All VAT work is
    float32. All VAT forwards use batch statistics without updating BN buffers.
    """
    x = x.detach().float()
    with vat_batch_statistics(model), torch.autocast(device_type=x.device.type, enabled=False):
        with torch.no_grad():
            target = model(x).softmax(1).detach()
        direction = normalize_l2(torch.randn_like(x))
        for _ in range(power_iterations):
            direction = direction.detach().requires_grad_(True)
            divergence = F.kl_div(model(x + xi * direction).log_softmax(1), target, reduction='batchmean')
            gradient, = torch.autograd.grad(divergence, direction)
            nonzero = gradient.flatten(1).norm(dim=1).view(-1, 1, 1, 1) > 1e-12
            direction = torch.where(nonzero, normalize_l2(gradient), direction.detach()).detach()
        perturbation = (epsilon * direction).detach()
        loss = F.kl_div(model(x + perturbation).log_softmax(1), target, reduction='batchmean')
    return loss, perturbation, target


def fgsm_examples(model, x, y, epsilon=4/255):
    """Single FGSM ascent step using true labels, bounded in raw-pixel L-infinity."""
    x = x.detach().float()
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    with evaluation_mode(model), torch.enable_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        variable = x.clone().requires_grad_(True)
        loss = F.cross_entropy(model(variable), y)
        gradient, = torch.autograd.grad(loss, variable)
        pixels = (x * std + mean).clamp(0, 1)
        adversarial = (pixels + epsilon * gradient.sign()).clamp(0, 1)
        return ((adversarial - mean) / std).detach()


def mix_inputs_targets(x, targets, lam, permutation):
    mixed = lam * x + (1 - lam) * x[permutation]
    target = (lam * targets + (1 - lam) * targets[permutation]).detach()
    return mixed, target


def ict_loss(model, teacher, x, alpha=0.75):
    """Mix two U images and the EMA teacher's soft predictions with the SAME lambda."""
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        teacher.eval()
        targets = teacher(x.float()).softmax(1).detach()
    lam = float(np.random.beta(alpha, alpha))
    permutation = torch.randperm(len(x), device=x.device)
    mixed, target = mix_inputs_targets(x, targets, lam, permutation)
    predictions = model(mixed).float().softmax(1)
    loss = F.mse_loss(predictions, target)  # mean across N and C, documented in config.
    return loss, lam, target


@torch.no_grad()
def update_teacher(teacher, student, decay):
    for target, source in zip(teacher.parameters(), student.parameters()):
        target.mul_(decay).add_(source.detach(), alpha=1-decay)
    # BN running statistics are buffers, not parameters: copy the student's
    # current statistics explicitly so the eval-mode teacher does not go stale.
    for target, source in zip(teacher.buffers(), student.buffers()):
        target.copy_(source)
    teacher.eval()


def ict_coefficient(cfg, epoch):
    if cfg.ict_rampup_epochs == 0:
        return cfg.ict_weight
    progress = min(1.0, epoch / cfg.ict_rampup_epochs)
    return cfg.ict_weight * math.exp(-5 * (1 - progress) ** 2)


def stage_result(history, best_acc, best_epoch, completed):
    return dict(best_val_acc=best_acc, best_epoch=best_epoch, epochs=completed,
                train_seconds=sum(row['seconds'] for row in history))


def train_stage(cfg, seed, stage_dir, labelled_ds, val_ds, device, mode='supervised',
                initial_checkpoint=None, unlabeled_ds=None, model_factory=None, stop_after_epoch=None,
                train_eval_ds=None):
    if mode not in ('supervised', 'vat', 'ict', 'adversarial', 'fixmatch', 'combined'):
        raise ValueError(mode)
    if mode in ('ict', 'combined') and (unlabeled_ds is None or len(unlabeled_ds) < 2):
        raise ValueError('ICT requires at least two unlabeled images.')
    if mode == 'fixmatch' and (unlabeled_ds is None or len(unlabeled_ds) == 0):
        raise ValueError('FixMatch requires unlabeled views; use supervised for the control.')
    if mode in ('supervised', 'adversarial') and unlabeled_ds is not None:
        raise ValueError('This mode must not consume unlabeled data.')
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    last_path = stage_dir / 'last.pt'
    baseline = initial_checkpoint is None
    epochs = cfg.baseline_epochs if baseline else cfg.finetune_epochs
    lr = cfg.baseline_lr if baseline else cfg.finetune_lr
    seed_everything(seed)
    model = (model_factory() if model_factory is not None else
             make_model(pretrained=False)).to(device)
    if initial_checkpoint is not None and not last_path.exists():
        model.load_state_dict(load_checkpoint(initial_checkpoint)['model'])
    teacher = copy.deepcopy(model).eval().requires_grad_(False) if mode in ('ict', 'combined') else None
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.momentum,
                               nesterov=True, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=cfg.plateau_factor,
        patience=cfg.plateau_patience, threshold=0.0, threshold_mode='abs', min_lr=cfg.min_lr)
    # Keep VAT's finite-difference search in fp32; the other modes support AMP.
    amp_enabled = cfg.amp and device.type == 'cuda' and mode != 'vat'
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    val_loader = evaluation_loader(val_ds, cfg)
    train_eval_loader = evaluation_loader(train_eval_ds, cfg) if train_eval_ds is not None else None
    history, completed, best_epoch, best_acc = [], 0, 0, -1.0
    best_fgsm_model, best_fgsm_acc, best_fgsm_clean_acc, best_fgsm_epoch = None, None, None, 0
    successful_updates = 0
    if last_path.exists():
        saved = load_checkpoint(last_path)
        if saved['mode'] != mode:
            raise ValueError('Checkpoint mode mismatch.')
        saved_cfg = Config(**saved['config'])
        compare = common_settings if mode == 'supervised' else identity_config
        if compare(saved_cfg) != compare(cfg):
            raise RuntimeError('Training settings changed; use a new experiment.')
        if saved['epoch'] > epochs:
            raise ValueError('Epoch target cannot be below completed training.')
        successful_updates = saved['successful_updates']
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        if teacher is not None:
            teacher.load_state_dict(saved['teacher'])
        history, completed = saved['history'], saved['epoch']
        best_model, best_acc, best_epoch = saved['best_model'], saved['best_acc'], saved['best_epoch']
        if mode == 'adversarial':
            if 'best_fgsm_model' not in saved:
                raise ValueError('Old adversarial last.pt lacks FGSM selection history. Restart from baseline.')
            best_fgsm_model = saved['best_fgsm_model']
            best_fgsm_acc = saved['best_fgsm_acc']
            best_fgsm_clean_acc = saved['best_fgsm_clean_acc']
            best_fgsm_epoch = saved['best_fgsm_epoch']
        save_csv(stage_dir / 'history.csv', history)
    else:
        best_acc = evaluate(model, val_loader, device)['acc']
        best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if mode == 'adversarial':
            best_fgsm_acc = evaluate_fgsm(model, val_loader, device, cfg.adversarial_epsilon)
            best_fgsm_clean_acc = best_acc
            best_fgsm_model = {k: v.clone() for k, v in best_model.items()}
    atomic_torch(stage_dir / 'best.pt', dict(model=best_model, val_acc=best_acc, epoch=best_epoch))
    def result():
        return dict(**stage_result(history, best_acc, best_epoch, completed),
                    best_val_fgsm_acc=best_fgsm_acc, best_fgsm_epoch=best_fgsm_epoch if mode == 'adversarial' else None,
                    clean_acc_at_best_fgsm=best_fgsm_clean_acc)
    def save_fgsm_best():
        if mode == 'adversarial':
            atomic_torch(stage_dir/'best_fgsm.pt', dict(model=best_fgsm_model, val_acc=best_fgsm_clean_acc,
                         val_fgsm_acc=best_fgsm_acc, epoch=best_fgsm_epoch, selection_metric='val_fgsm_acc'))
    save_fgsm_best()
    limit = epochs if stop_after_epoch is None else min(epochs, stop_after_epoch)
    if limit < 1:
        raise ValueError('stop_after_epoch must be positive or None.')
    if completed >= limit:
        return result()

    writer = SummaryWriter(str(stage_dir / 'tensorboard'), purge_step=completed+1)
    writer.add_text('stage', mode, 0)
    if completed == 0:
        writer.add_scalar('val/accuracy', best_acc, 0)
        if mode == 'adversarial':
            writer.add_scalar('metrics/val_fgsm_acc', best_fgsm_acc, 0)
    try:
        for epoch in range(completed+1, epochs+1):
            started = time.perf_counter()
            epoch_seed = seed * 100000 + epoch + (0 if baseline else 10000)
            seed_everything(epoch_seed)
            dl_l = epoch_loader(labelled_ds, cfg.batch_size, cfg, epoch_seed)
            dl_u = (epoch_loader(unlabeled_ds, cfg.unlabeled_batch_size, cfg, epoch_seed+50000)
                    if unlabeled_ds is not None else None)
            it_u = iter(dl_u) if dl_u is not None else None
            model.train()
            sums = {k: 0.0 for k in ('loss_total', 'loss_supervised', 'loss_regularizer',
                                     'perturb_l2', 'perturb_linf_pixels', 'mix_lambda')}
            if mode == 'combined':
                sums.update({f'loss_{term}{suffix}': 0.0
                             for term in ('fixmatch', 'vat', 'ict', 'adversarial')
                             for suffix in ('', '_weighted')})
                sums['loss_clean_weighted'] = 0.0
            correct, count = 0, 0
            lr_values, skipped_updates = [], 0
            accepted, seen_u, confidence_sum = 0, 0, 0.0
            accepted_unique = set()
            accepted_classes = np.zeros(10, dtype=np.int64)
            weight = (cfg.vat_weight if mode == 'vat' else ict_coefficient(cfg, epoch)
                      if mode == 'ict' else cfg.adversarial_weight if mode == 'adversarial'
                      else cfg.lambda_u if mode == 'fixmatch' else 1.0 if mode == 'combined' else 0.0)
            for x_l, y_l in dl_l:
                if successful_updates < cfg.warmup_epochs * cfg.steps_per_epoch:
                    for group in optimizer.param_groups:
                        group['lr'] = warmup_lr(cfg, lr, successful_updates)
                lr_values.append(optimizer.param_groups[0]['lr'])
                x_l, y_l = x_l.to(device), y_l.to(device)
                u_batch = next(it_u) if it_u is not None else None
                x_u = u_batch[0].to(device) if u_batch is not None else None
                optimizer.zero_grad(set_to_none=True)
                l2, linf, mixing = 0.0, 0.0, 0.0
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    if mode in ('fixmatch', 'combined'):
                        x_s = u_batch[1].to(device)
                        mixed_logits = model(torch.cat([x_l, x_u, x_s]))
                        logits, logits_w, logits_s = mixed_logits.split([len(x_l), len(x_u), len(x_s)])
                    else:
                        logits = model(x_l)
                    supervised = F.cross_entropy(logits, y_l)
                    regularizer = supervised.new_zeros(())
                    if mode in ('fixmatch', 'combined'):
                        regularizer, mask, confidence, targets = fixmatch_loss(logits_w, logits_s, cfg.threshold)
                        accepted += int(mask.sum().item())
                        seen_u += len(mask)
                        confidence_sum += confidence.sum().item()
                        mask_np = mask.cpu().numpy()
                        accepted_unique.update(u_batch[2].numpy()[mask_np].tolist())
                        accepted_classes += np.bincount(targets.cpu().numpy()[mask_np], minlength=10)
                    elif mode == 'vat':
                        # Equal L/U batches give equal weight to their average VAT losses.
                        # The n=0 VAT branch measures VAT on labelled examples alone.
                        x_vat = torch.cat([x_l, x_u]) if x_u is not None else x_l
                        regularizer, perturbation, _ = vat_loss(model, x_vat, cfg.vat_epsilon,
                                                               cfg.vat_xi, cfg.vat_power_iterations)
                        l2 = perturbation.flatten(1).norm(dim=1).mean().item()
                    elif mode == 'ict':
                        regularizer, mixing, _ = ict_loss(model, teacher, x_u, cfg.ict_alpha)
                    elif mode == 'adversarial':
                        x_adv = fgsm_examples(model, x_l, y_l, cfg.adversarial_epsilon)
                        regularizer = F.cross_entropy(model(x_adv), y_l)
                        std = x_l.new_tensor(STD).view(1, 3, 1, 1)
                        linf = ((x_adv-x_l)*std).abs().flatten(1).amax(1).mean().item()
                    if mode == 'combined':
                        fm = regularizer
                        vat, perturbation, _ = vat_loss(model, torch.cat([x_l, x_u]),
                                                       cfg.vat_epsilon, cfg.vat_xi, cfg.vat_power_iterations)
                        ict, mixing, _ = ict_loss(model, teacher, x_u, cfg.ict_alpha)
                        x_adv = fgsm_examples(model, x_l, y_l, cfg.adversarial_epsilon)
                        adv = F.cross_entropy(model(x_adv), y_l)
                        terms = dict(fixmatch=fm, vat=vat, ict=ict, adversarial=adv)
                        weights = dict(fixmatch=cfg.lambda_u, vat=cfg.vat_weight,
                                       ict=ict_coefficient(cfg, epoch), adversarial=cfg.adversarial_weight)
                        regularizer = sum(weights[k]*v for k, v in terms.items())
                        clean_weighted = (1-cfg.adversarial_weight)*supervised
                        loss = clean_weighted + regularizer
                        l2 = perturbation.flatten(1).norm(dim=1).mean().item()
                        std = x_l.new_tensor(STD).view(1, 3, 1, 1)
                        linf = ((x_adv-x_l)*std).abs().flatten(1).amax(1).mean().item()
                        for key, value in terms.items():
                            sums[f'loss_{key}'] += value.item()
                            sums[f'loss_{key}_weighted'] += weights[key]*value.item()
                        sums['loss_clean_weighted'] += clean_weighted.item()
                    else:
                        loss = ((1-weight)*supervised + weight*regularizer if mode == 'adversarial'
                                else supervised + weight*regularizer)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss: {mode}, epoch {epoch}.')
                scaler.scale(loss).backward()
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    successful_updates += 1
                    if teacher is not None:
                        update_teacher(teacher, model, cfg.ict_ema_decay)
                else:
                    skipped_updates += 1
                for key, value in dict(loss_total=loss.item(), loss_supervised=supervised.item(),
                                       loss_regularizer=regularizer.item(), perturb_l2=l2,
                                       perturb_linf_pixels=linf, mix_lambda=mixing).items():
                    sums[key] += value
                correct += (logits.argmax(1) == y_l).sum().item()
                count += len(y_l)
            val = evaluate(model, val_loader, device)  # Student for ALL methods; EMA is target-only.
            train_eval = evaluate(model, train_eval_loader, device) if train_eval_loader is not None else None
            teacher_val = evaluate(teacher, val_loader, device) if teacher is not None else None
            val_fgsm = evaluate_fgsm(model, val_loader, device, cfg.adversarial_epsilon) if mode == 'adversarial' else None
            if successful_updates >= cfg.warmup_epochs * cfg.steps_per_epoch:
                scheduler.step(val['acc'])
            if val['acc'] > best_acc:
                best_acc, best_epoch = val['acc'], epoch
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if mode == 'adversarial' and val_fgsm > best_fgsm_acc:
                best_fgsm_acc, best_fgsm_epoch, best_fgsm_clean_acc = val_fgsm, epoch, val['acc']
                best_fgsm_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            row = dict(epoch=epoch, lr=float(np.mean(lr_values)), regularizer_weight=weight,
                       lr_first=lr_values[0], lr_last=lr_values[-1],
                       successful_updates=successful_updates, skipped_updates=skipped_updates,
                       best_epoch=best_epoch, epochs_since_best=epoch-best_epoch,
                       mask_ratio=accepted/seen_u if seen_u else 0.0,
                       accepted_examples=accepted, sampled_unlabeled=seen_u,
                       accepted_unique=len(accepted_unique),
                       mean_confidence=confidence_sum/seen_u if seen_u else 0.0,
                       **{k: v/cfg.steps_per_epoch for k, v in sums.items()},
                       train_acc=correct/count, val_acc=val['acc'], val_loss=val['loss'],
                       train_eval_acc=train_eval['acc'] if train_eval is not None else None,
                       train_eval_loss=train_eval['loss'] if train_eval is not None else None,
                       val_predicted_classes=val.get('predicted_classes'),
                       val_dominant_class_fraction=val.get('dominant_class_fraction'),
                       val_prediction_entropy=val.get('prediction_entropy'),
                       teacher_val_acc=teacher_val['acc'] if teacher_val is not None else None,
                       teacher_val_loss=teacher_val['loss'] if teacher_val is not None else None,
                       teacher_predicted_classes=teacher_val['predicted_classes'] if teacher_val is not None else None,
                       teacher_dominant_class_fraction=teacher_val['dominant_class_fraction'] if teacher_val is not None else None,
                       val_fgsm_acc=val_fgsm, best_val_fgsm_acc=best_fgsm_acc,
                       best_fgsm_epoch=best_fgsm_epoch if mode == 'adversarial' else None,
                       clean_acc_at_best_fgsm=best_fgsm_clean_acc,
                       best_val_acc=best_acc, seconds=time.perf_counter()-started)
            row.update({f'accepted_{name}': int(accepted_classes[c]) for c, name in enumerate(CLASSES)})
            row.update({f'val_predicted_{name}': val.get('class_counts', [None]*10)[c] for c, name in enumerate(CLASSES)})
            history.append(row)
            atomic_torch(last_path, dict(model=model.state_dict(), teacher=teacher.state_dict() if teacher else None,
                                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                        scaler=scaler.state_dict(), epoch=epoch, history=history,
                                        best_model=best_model, best_acc=best_acc, best_epoch=best_epoch,
                                        seed=seed, mode=mode, config=asdict(cfg),
                                        best_fgsm_model=best_fgsm_model, best_fgsm_acc=best_fgsm_acc,
                                        best_fgsm_clean_acc=best_fgsm_clean_acc, best_fgsm_epoch=best_fgsm_epoch,
                                        successful_updates=successful_updates))
            atomic_torch(stage_dir / 'best.pt', dict(model=best_model, val_acc=best_acc, epoch=best_epoch))
            save_fgsm_best()
            save_csv(stage_dir / 'history.csv', history)
            for key, value in row.items():
                if key != 'epoch' and value is not None:
                    writer.add_scalar(f'metrics/{key}', value, epoch)
            writer.flush()
            diagnostic = (f', val_FGSM={val_fgsm:.3f}, best_FGSM={best_fgsm_acc:.3f} @ {best_fgsm_epoch}'
                          if mode == 'adversarial' else
                          f', teacher_val={teacher_val["acc"]:.3f}' if teacher_val is not None else '')
            print(f'{stage_dir.name}: {epoch}/{epochs}, val={val["acc"]:.3f}, '
                  f'best={best_acc:.3f} @ {best_epoch}, lr={row["lr"]:.2g}, '
                  f'reg={row["loss_regularizer"]:.5f}{diagnostic}, {row["seconds"]:.1f}s', flush=True)
            completed = epoch
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                break
    finally:
        writer.close()
    return result()


def source_hash():
    return hashlib.sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest()


def common_settings(cfg):
    fields = ('labels_per_class', 'val_per_class', 'split_seed', 'baseline_epochs',
              'steps_per_epoch', 'batch_size', 'eval_batch_size', 'baseline_lr', 'finetune_lr',
              'momentum', 'weight_decay', 'workers', 'amp', 'warmup_epochs',
              'warmup_start_factor', 'plateau_patience', 'plateau_factor', 'min_lr')
    return {key: getattr(cfg, key) for key in fields}


def create_experiment(cfg, drive_root):
    import platform
    import torchvision
    cfg.validate()
    environment = dict(python=platform.python_version(), torch=torch.__version__,
                       torchvision=torchvision.__version__, numpy=np.__version__,
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    signature = dict(config=identity_config(cfg), code_sha256=source_hash(), environment=environment)
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(drive_root) / f'wrn_revised_{cfg.method}_{digest}'
    root.mkdir(parents=True, exist_ok=True)
    record_epoch_target(cfg, root)
    atomic_json(root/'config.json', signature)
    atomic_json(root/'initialization.json', dict(architecture='WideResNet-28-2', pretrained=False, parameters=1467610))
    (root/'stl10_consistency.py').write_text(Path(__file__).read_text(encoding='utf-8'), encoding='utf-8')
    shared_signature = dict(common=common_settings(cfg), code_sha256=source_hash(), environment=environment)
    shared_digest = hashlib.sha256(json.dumps(shared_signature, sort_keys=True).encode()).hexdigest()[:12]
    shared_root = Path(drive_root) / '_shared_wrn_revised_baselines' / shared_digest
    atomic_json(root/'shared_baseline.json', dict(path=str(shared_root.resolve()), signature=shared_signature))
    hypotheses = {
        'combined': 'Joint FixMatch + VAT + ICT + FGSM may complement one another, but conflicting '
                    'targets or excessive regularization may reduce accuracy. Compare to the shared '
                    'supervised control and individual methods; this is ONE additional hypothesis.',
        'fixmatch': 'FixMatch на weak/strong U може покращити узагальнення проти supervised-контролю. '
                    'Конкурентна гіпотеза: впевнені помилки та сторонні категорії U обмежать користь.',
        'vat': 'VAT на L+U може покращити точність завдяки локальній стійкості передбачень. '
               'Конкурентна гіпотеза: сторонні категорії U або невдалий epsilon обмежать користь. '
               'VAT на L без U — окремий контроль ефекту нерозмічених даних.',
        'ict': 'ICT може покращити узагальнення, узгоджуючи прогноз на суміші зображень із '
               'сумішшю soft-targets EMA teacher. Конкурентна гіпотеза: невпевнений teacher '
               'і суміші сторонніх категорій даватимуть мало користі або шкодитимуть.',
        'adversarial': 'FGSM Adversarial Training може покращити точність на FGSM-збурених '
                       'даних, але зменшити звичайну точність. Конкурентна гіпотеза: '
                       'регуляризація покращить обидві метрики.',
    }
    journal = root/'journal.md'
    if not journal.exists():
        journal.write_text(
            f'# {cfg.method.upper()} — окремий експеримент\n\n## Hypothesis (до запуску)\n'
            + hypotheses[cfg.method] + '\n\n## Protocol\n'
            f'WideResNet-28-2 з нуля; {cfg.labels_per_class} справжніх міток/клас; '
            f'{cfg.val_per_class*10} додаткових validation-міток; seeds={list(cfg.seeds)}. '
            'Однакові supervised baseline та контроль донавчання для всіх чотирьох ноутбуків. '
            'Налаштування повністю записані в config.json. Кожна гілка стартує з одного baseline, '
            'не з попереднього розміру U. Пули вкладені, випадкові та однакові для VAT і ICT. '
            'VAT використовує L+U, ICT — U для consistency-loss; AT використовує лише L. '
            'VAT-проходи використовують batch-статистики без оновлення running buffers BN. '
            'ICT додатково логує validation student та EMA teacher; алгоритм ICT не змінено. '
            'FixMatch дає hard-target зі слабкої версії впевнених U для сильної версії, без EMA. '
            'Зберігаємо best.pt за clean validation accuracy та додатково best_fgsm.pt '
            'для AT за FGSM validation accuracy (epsilon такий самий, як у навчанні). '
            'Scheduler залишається за clean validation accuracy, щоб не змінювати навчальний протокол. '
            'ICT teacher використовується тільки для цілей. Test — після всіх гілок.\n\n'
            '## Limitations\nПочаткові гіперпараметри, не оптимізовані значення. Один seed '
            'не дає оцінки розкиду. Однакові optimizer updates не означають однакового GPU-часу. '
            'Методи адаптовані до нашого warm-start протоколу; це не точне відтворення статей. '
            'FGSM evaluation — одно-крокова перевірка, не доказ загальної adversarial-стійкості.\n\n'
            'Warm-up 5 епох за замовчуванням, потім ReduceLROnPlateau за validation accuracy. '
            'Фактичні LR можуть різнитися, правила scheduler однакові. Донавчання можна '
            'продовжити до більшого спільного бюджету без скидання optimizer/teacher. '
            'Найкращий checkpoint зберігається незалежно від останнього.\n\n'
            '## Result\nЗаповнити з summary.csv.\n\n## Conclusion\nЗаповнити після вимірювань.\n', encoding='utf-8')
    print('Experiment:', root)
    print('Shared baseline/control:', shared_root)
    return root


def record_epoch_target(cfg, root):
    root = Path(root)
    path = root / 'epoch_targets.json'
    history = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    if history:
        previous = history[-1]['finetune_epochs']
        if cfg.finetune_epochs < previous:
            raise ValueError('Do not reduce finetune_epochs in an existing run.')
        if cfg.finetune_epochs != previous and (root / 'test_started.json').exists():
            raise RuntimeError('Test evaluation has started; do not tune or extend this run after test.')
    if not history or cfg.finetune_epochs != history[-1]['finetune_epochs']:
        history.append(dict(finetune_epochs=cfg.finetune_epochs, requested_at_utc=time.time()))
        atomic_json(path, history)


def validate_experiment(cfg, root):
    cfg.validate()
    manifest = json.loads((Path(root)/'config.json').read_text(encoding='utf-8'))
    if manifest['config'] != json.loads(json.dumps(identity_config(cfg))) or manifest['code_sha256'] != source_hash():
        raise RuntimeError('Config/code changed. Rerun create_experiment() for a new folder.')


def stage_plan(cfg):
    if cfg.method == 'adversarial':
        return [('adversarial', 0)]
    counts = (0,) + tuple(cfg.unlabeled_counts) if cfg.method == 'vat' else cfg.unlabeled_counts
    return [(cfg.method, count) for count in counts]


def copy_shared_stage(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('best.pt', 'last.pt', 'history.csv'):
        shutil.copy2(source/name, destination/name)
    if (source/'tensorboard').exists():
        shutil.copytree(source/'tensorboard', destination/'tensorboard', dirs_exist_ok=True)
    atomic_json(destination/'shared_source.json', dict(path=str(source)))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def reuse_supervised_stages(cfg, experiment_root, previous_root):
    """Import only the existing baseline/control, with provenance and guards.

    Never import adversarial checkpoints, mutate the old run, or reset a resumed new run.
    Full validation happens before copying any file. Controls are imported at
    their completed budget so later extensions can create a new snapshot.
    """
    root, previous = Path(experiment_root), Path(previous_root)
    validate_experiment(cfg, root)
    old_manifest = json.loads((previous/'config.json').read_text(encoding='utf-8'))
    new_manifest = json.loads((root/'config.json').read_text(encoding='utf-8'))
    old_values = {**old_manifest['config'], 'finetune_epochs': cfg.finetune_epochs}
    old_cfg = Config(**old_values)
    if common_settings(old_cfg) != common_settings(cfg):
        raise ValueError('Baseline/control settings differ from the previous run.')
    if not set(cfg.seeds).issubset(set(old_cfg.seeds)):
        raise ValueError('Previous run does not contain the requested seeds.')
    shared = Path(json.loads((root/'shared_baseline.json').read_text(encoding='utf-8'))['path'])
    records = []
    for seed in cfg.seeds:
        split_path = previous/f'seed_{seed}/splits.json'
        if not split_path.exists():
            raise FileNotFoundError(f'Missing original split: {split_path}')
        records.append(dict(source=str(split_path), destination=str(root/f'seed_{seed}/splits.json'),
                            sha256=file_sha256(split_path)))
        for stage in ('baseline', 'control'):
            source = previous/f'seed_{seed}'/stage
            if not (source/'last.pt').exists() and (source/'shared_source.json').exists():
                source = Path(json.loads((source/'shared_source.json').read_text(encoding='utf-8'))['path'])
            last = load_checkpoint(source/'last.pt')
            best = load_checkpoint(source/'best.pt')
            if last.get('mode') != 'supervised' or last.get('seed') != seed:
                raise ValueError(f'{source}: expected a supervised checkpoint for seed {seed}.')
            checkpoint_cfg = Config(**last['config'])
            if common_settings(checkpoint_cfg) != common_settings(cfg):
                raise ValueError(f'{source}: checkpoint training settings differ.')
            if stage == 'baseline' and last['epoch'] != cfg.baseline_epochs:
                raise ValueError('Baseline must have completed the configured budget.')
            if stage == 'control' and not 1 <= last['epoch'] <= cfg.finetune_epochs:
                raise ValueError('Control checkpoint exceeds the requested finetuning budget.')
            if best['epoch'] != last['best_epoch'] or best['val_acc'] != last['best_acc']:
                raise ValueError(f'{source}: inconsistent best/last metadata.')
            for name, tensor in last['best_model'].items():
                if name not in best['model'] or not torch.equal(tensor, best['model'][name]):
                    raise ValueError(f'{source}: best.pt differs from last.pt best weights.')
            directory = shared/f'seed_{seed}'/(stage if stage == 'baseline' else f'control_{last["epoch"]:05d}')
            for name in ('best.pt', 'last.pt', 'history.csv'):
                path = source/name
                records.append(dict(source=str(path), destination=str(directory/name), sha256=file_sha256(path)))
    provenance = dict(previous_root=str(previous.resolve()), files=records,
                      previous_environment=old_manifest.get('environment'),
                      current_environment=new_manifest.get('environment'))
    manifest_path = root/'reused_supervised_stages.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8')) != provenance:
            raise ValueError('The original checkpoint source changed; use a new experiment folder.')
        return  # Never overwrite checkpoints after training has resumed.
    if any(p.parent.name not in ('baseline', 'control') for p in root.glob('seed_*/*/last.pt')):
        raise RuntimeError('Cannot change baseline after method training has started.')
    for item in records:
        destination = Path(item['destination'])
        if destination.exists() and file_sha256(destination) != item['sha256']:
            raise ValueError(f'Refusing to replace a different checkpoint: {destination}')
    for item in records:
        destination = Path(item['destination'])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item['source'], destination)
    atomic_json(manifest_path, provenance)
    print('Reused supervised baseline/control. Method branches will start from baseline best.pt.')


def run_experiment(cfg, experiment_root, data_root, allow_cpu=False, stop_after_epoch=None):
    root = Path(experiment_root)
    validate_experiment(cfg, root)
    record_epoch_target(cfg, root)
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError('Select a GPU runtime in Colab.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (root/'training_complete.json').unlink(missing_ok=True)
    paths, y, _ = prepare_data(data_root)
    train_tf, eval_tf = make_transforms()
    shared_manifest = json.loads((root/'shared_baseline.json').read_text(encoding='utf-8'))
    shared_root = Path(shared_manifest['path'])
    rows = []
    for seed in cfg.seeds:
        seed_root = root/f'seed_{seed}'
        seed_root.mkdir(exist_ok=True)
        split = make_split(y, cfg, seed)
        if (seed_root/'splits.json').exists() and json.loads((seed_root/'splits.json').read_text()) != split:
            raise ValueError('Reconstructed split differs from the saved original split.')
        atomic_json(seed_root/'splits.json', split)
        lab, val = np.asarray(split['labelled']), np.asarray(split['val'])
        labelled_ds = BinaryImages(paths['train'], lab, y[lab], train_tf)
        labelled_eval_ds = BinaryImages(paths['train'], lab, y[lab], eval_tf)
        val_ds = BinaryImages(paths['train'], val, y[val], eval_tf)
        shared_seed = shared_root/f'seed_{seed}'
        baseline_path = shared_seed/'baseline'/'best.pt'
        for stage, initial in [('baseline', None), ('control', baseline_path)]:
            # Snapshot controls by budget: extending VAT must not silently change
            # the 100-epoch control already used by ICT or AT.
            shared_stage = shared_seed / (f'control_{cfg.finetune_epochs:05d}' if stage == 'control' else stage)
            if stage == 'control' and not (shared_stage/'last.pt').exists():
                candidates = [p for p in shared_seed.glob('control_*')
                              if p.name[8:].isdigit() and int(p.name[8:]) < cfg.finetune_epochs
                              and (p/'last.pt').exists()]
                if candidates:
                    previous = max(candidates, key=lambda p: int(p.name[8:]))
                    shutil.copytree(previous, shared_stage, dirs_exist_ok=True)
            metrics = train_stage(cfg, seed, shared_stage, labelled_ds, val_ds, device,
                                  mode='supervised', initial_checkpoint=initial)
            copy_shared_stage(shared_stage, seed_root/stage)
            rows.append(dict(seed=seed, stage=stage, method='supervised', n_unlabeled=0,
                             checkpoint=f'seed_{seed}/{stage}/best.pt', **metrics))
            save_csv(root/'validation_summary.csv', rows)
        total_u = paths['unlabeled'].stat().st_size // (3*96*96)
        selections = (select_unlabeled_pools(total_u, cfg.unlabeled_counts, seed)
                      if cfg.unlabeled_counts else {})
        for method, n in stage_plan(cfg):
            name = f'{method}_{n:05d}'
            directory = seed_root/name
            selected = selections[n] if n else np.array([], dtype=np.int64)
            atomic_json(directory/'selection.json', dict(n_unlabeled=n, indices=selected.tolist(),
                                                        strategy='random_nested', initial_checkpoint=str(baseline_path)))
            u_ds = (UnlabeledViews(paths['unlabeled'], selected, train_tf, strong_transform())
                    if method in ('fixmatch', 'combined') else
                    BinaryImages(paths['unlabeled'], selected, np.full(n,-1), train_tf) if n else None)
            metrics = train_stage(cfg, seed, directory, labelled_ds, val_ds, device, mode=method,
                                  initial_checkpoint=baseline_path, unlabeled_ds=u_ds, stop_after_epoch=stop_after_epoch,
                                  train_eval_ds=labelled_eval_ds)
            rows.append(dict(seed=seed, stage=name, method=method, n_unlabeled=n,
                             checkpoint=f'seed_{seed}/{name}/best.pt', **metrics))
            save_csv(root/'validation_summary.csv', rows)
    if all(row['epochs'] == (cfg.baseline_epochs if row['stage'] == 'baseline' else cfg.finetune_epochs) for row in rows):
        atomic_json(root/'training_complete.json', dict(config=asdict(cfg), stages=len(rows)))
    return rows


def evaluate_fgsm(model, loader, device, epsilon):
    correct, count = 0, 0
    model.eval()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        attacked = fgsm_examples(model, x, y, epsilon)
        with torch.no_grad():
            correct += (model(attacked).argmax(1) == y).sum().item()
        count += len(y)
    return correct/count


def audit_previous_validation(cfg, previous_root, data_root, allow_cpu=False):
    """Evaluate existing saved models on validation, without training or test access."""
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError('Select a GPU runtime for the validation audit.')
    previous = Path(previous_root)
    paths, y, _ = prepare_data(data_root)
    _, transform = make_transforms()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    for seed in cfg.seeds:
        split = json.loads((previous/f'seed_{seed}/splits.json').read_text())
        if split != make_split(y, cfg, seed):
            raise ValueError('Validation split differs from the original run.')
        indices = np.asarray(split['val'])
        loader = evaluation_loader(BinaryImages(paths['train'], indices, y[indices], transform), cfg)
        saved_stages = [('baseline', 'best.pt'), ('control', 'best.pt')]
        for method, n in stage_plan(cfg):
            saved_stages.extend([(f'{method}_{n:05d}', 'best.pt'), (f'{method}_{n:05d}', 'last.pt')])
        for stage, filename in saved_stages:
            path = previous/f'seed_{seed}'/stage/filename
            if not path.exists():
                continue  # A source run from another method can still supply the supervised stages.
            checkpoint = load_checkpoint(path)
            model = make_model().to(device)
            model.load_state_dict(checkpoint['model'])
            clean = evaluate(model, loader, device)
            attacked = evaluate_fgsm(model, loader, device, cfg.adversarial_epsilon) if cfg.method == 'adversarial' else None
            rows.append(dict(seed=seed, stage=stage, checkpoint=filename, model='student', epoch=checkpoint['epoch'],
                             val_acc=clean['acc'], val_fgsm_acc=attacked,
                             predicted_classes=clean['predicted_classes'], dominant_class_fraction=clean['dominant_class_fraction']))
            if cfg.method == 'ict' and checkpoint.get('teacher') is not None:
                model.load_state_dict(checkpoint['teacher'])
                metrics = evaluate(model, loader, device)
                rows.append(dict(seed=seed, stage=stage, checkpoint=filename, model='EMA teacher', epoch=checkpoint['epoch'],
                                 val_acc=metrics['acc'], val_fgsm_acc=None,
                                 predicted_classes=metrics['predicted_classes'], dominant_class_fraction=metrics['dominant_class_fraction']))
    return rows


def final_evaluation(cfg, experiment_root, data_root):
    root = Path(experiment_root)
    validate_experiment(cfg, root)
    if not (root/'training_complete.json').exists():
        raise RuntimeError('Complete all training before evaluating test.')
    complete = json.loads((root/'training_complete.json').read_text(encoding='utf-8'))
    if complete['config'] != json.loads(json.dumps(asdict(cfg))):
        raise RuntimeError('Complete all training at the new epoch target before test.')
    for seed in cfg.seeds:
        stages = [('baseline', cfg.baseline_epochs), ('control', cfg.finetune_epochs)] + [
            (f'{method}_{n:05d}', cfg.finetune_epochs) for method, n in stage_plan(cfg)]
        for stage, expected in stages:
            last = root/f'seed_{seed}'/stage/'last.pt'
            if not last.exists() or load_checkpoint(last)['epoch'] != expected:
                raise RuntimeError('Complete all training at equal budgets before test.')
    atomic_json(root/'test_started.json', dict(config=asdict(cfg)))
    paths, _, y_test = prepare_data(data_root)
    _, eval_tf = make_transforms()
    dataset = BinaryImages(paths['test'], np.arange(len(y_test)), y_test, eval_tf)
    loader = evaluation_loader(dataset, cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with (root/'validation_summary.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['checkpoint_selection'] = 'clean_validation'
    for row in list(rows):
        if row['method'] == 'adversarial':
            extra = dict(row)
            checkpoint = (root/row['checkpoint']).with_name('best_fgsm.pt')
            selected = load_checkpoint(checkpoint)
            extra.update(stage='adversarial_fgsm_selected', checkpoint=str(checkpoint.relative_to(root)),
                         best_epoch=selected['epoch'], best_val_acc=selected['val_acc'],
                         checkpoint_selection='fgsm_validation')
            rows.append(extra)
    for row in rows:
        checkpoint = root/row['checkpoint']
        suffix = '_fgsm_selected' if row['checkpoint_selection'] == 'fgsm_validation' else ''
        path = checkpoint.parent/f'test_metrics{suffix}.json'
        if path.exists():
            metrics = json.loads(path.read_text(encoding='utf-8'))
        else:
            model = make_model(pretrained=False).to(device)
            model.load_state_dict(load_checkpoint(checkpoint)['model'])
            clean, probabilities, truth = evaluate(model, loader, device, return_predictions=True)
            predictions = probabilities.argmax(1)
            metrics = dict(test_acc=clean['acc'], test_loss=clean['loss'],
                           test_fgsm_acc=evaluate_fgsm(model, loader, device, cfg.adversarial_epsilon)
                           if cfg.evaluate_fgsm else None)
            metrics.update({f'test_acc_{name}': float((predictions[truth==c]==c).mean())
                            for c,name in enumerate(CLASSES)})
            np.savez_compressed(checkpoint.parent/f'test_predictions{suffix}.npz', probabilities=probabilities, labels=truth)
            atomic_json(path, metrics)
        row.update(metrics)
        with SummaryWriter(str(checkpoint.parent/'tensorboard')) as writer:
            writer.add_scalar(f'test{suffix}/clean_accuracy', metrics['test_acc'], int(row['best_epoch']))
            if metrics['test_fgsm_acc'] is not None:
                writer.add_scalar(f'test{suffix}/fgsm_accuracy', metrics['test_fgsm_acc'], int(row['best_epoch']))
    for seed in cfg.seeds:
        subset = [row for row in rows if int(row['seed']) == seed]
        base = next(row for row in subset if row['stage']=='baseline')
        control = next(row for row in subset if row['stage']=='control')
        vat0 = next((row for row in subset if row['stage']=='vat_00000'), None)
        for row in subset:
            row['gain_vs_baseline_pp'] = 100*(row['test_acc']-base['test_acc'])
            row['gain_vs_control_pp'] = 100*(row['test_acc']-control['test_acc'])
            row['gain_vs_vat_labeled_only_pp'] = 100*(row['test_acc']-vat0['test_acc']) if vat0 else None
    save_csv(root/'summary.csv', rows)
    return rows


