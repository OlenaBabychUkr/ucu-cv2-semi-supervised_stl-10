"""STL10: FixMatch with varying amounts of unlabeled data.

Standalone core embedded in stl10_cifar100_fixmatch_colab.ipynb.
CIFAR-100 pretrained ResNet-32; new STL10 classifier.
Warm-up, validation-driven LR reduction, extendable finetuning.
Current-model predictions on weak views supervise strong views at every update.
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
MEAN = (0.5070, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2761)


@dataclass
class Config:
    labels_per_class: int = 40
    val_per_class: int = 100
    unlabeled_counts: tuple = (0, 2500)
    seeds: tuple = (0,)
    split_seed: int = 2026
    baseline_epochs: int = 100
    finetune_epochs: int = 100
    steps_per_epoch: int = 64
    batch_size: int = 32
    unlabeled_batch_size: int = 32
    eval_batch_size: int = 256
    baseline_lr: float = 0.01
    finetune_lr: float = 0.003
    warmup_epochs: int = 5
    warmup_start_factor: float = 0.1
    plateau_patience: int = 10
    plateau_factor: float = 0.5
    min_lr: float = 1e-5
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lambda_u: float = 1.0
    threshold: float = 0.95
    workers: int = 2
    amp: bool = True

    def validate(self):
        if not 1 <= self.val_per_class < 500:
            raise ValueError('val_per_class must be between 1 and 499.')
        if not 1 <= self.labels_per_class <= 500 - self.val_per_class:
            raise ValueError('Labelled examples must fit outside validation.')
        counts = list(self.unlabeled_counts)
        if not counts or counts != sorted(set(counts)) or counts[0] != 0:
            raise ValueError('unlabeled_counts must be sorted, unique, and include 0.')
        if any(not isinstance(n, int) or n < 0 or n > 2500 for n in counts):
            raise ValueError('Counts must be integers, at most 2500 (50% of 5000).')
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError('Provide distinct seeds.')
        for name in ('baseline_epochs', 'finetune_epochs', 'steps_per_epoch',
                     'batch_size', 'unlabeled_batch_size', 'eval_batch_size'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive.')
        if self.workers < 0 or min(self.baseline_lr, self.finetune_lr) <= 0:
            raise ValueError('Invalid workers or learning rate.')
        if self.lambda_u < 0:
            raise ValueError('lambda_u must be nonnegative.')
        if not 0 <= self.threshold <= 1:
            raise ValueError('threshold must be between 0 and 1.')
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


# Architecture adapted from https://raw.githubusercontent.com/chenyaofo/pytorch-cifar-models/786c16252c0fc58ee9adac063f8337cc4a7a497a/pytorch_cifar_models/resnet.py
'''
Modified from https://raw.githubusercontent.com/pytorch/vision/v0.9.1/torchvision/models/resnet.py

BSD 3-Clause License

Copyright (c) Soumith Chintala 2016,
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
'''

def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class CifarResNet(nn.Module):

    def __init__(self, block, layers, num_classes=10):
        super(CifarResNet, self).__init__()
        self.inplanes = 16
        self.conv1 = conv3x3(3, 16)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, 16, layers[0])
        self.layer2 = self._make_layer(block, 32, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


PRETRAINED_URL = (
    'https://github.com/chenyaofo/pytorch-cifar-models/releases/download/'
    'resnet/cifar100_resnet32-84213ce6.pt'
)
ARCHITECTURE_REVISION = '786c16252c0fc58ee9adac063f8337cc4a7a497a'


def make_model(pretrained=False):
    model = CifarResNet(BasicBlock, [5, 5, 5], num_classes=100)
    if pretrained:
        weights = torch.hub.load_state_dict_from_url(
            PRETRAINED_URL, map_location='cpu', check_hash=True, weights_only=True)
        model.load_state_dict(weights, strict=True)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model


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
                initial_checkpoint=None, unlabeled_ds=None, model_factory=None,
                stop_after_epoch=None):
    """Resume at the last COMPLETED epoch (optimizer/scheduler/AMP included).

    Epoch seeds reconstruct sampling and augmentation after a disconnect. A partial
    epoch is repeated. All branches reset the optimizer and share baseline weights.
    stop_after_epoch is for interruption tests; configured schedule stays unchanged.
    """
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    last_path = stage_dir / 'last.pt'
    baseline = initial_checkpoint is None
    epochs = cfg.baseline_epochs if baseline else cfg.finetune_epochs
    lr = cfg.baseline_lr if baseline else cfg.finetune_lr
    seed_everything(seed)
    model = (model_factory() if model_factory is not None else
             make_model(pretrained=baseline and not last_path.exists())).to(device)
    if initial_checkpoint is not None and not last_path.exists():
        model.load_state_dict(load_checkpoint(initial_checkpoint)['model'])
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.momentum,
                               nesterov=True, weight_decay=cfg.weight_decay)
    # No fixed horizon: increasing finetune_epochs preserves this schedule.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=cfg.plateau_factor,
        patience=cfg.plateau_patience, threshold=0.0, threshold_mode='abs',
        min_lr=cfg.min_lr)
    amp_enabled = cfg.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    val_loader = evaluation_loader(val_ds, cfg)
    history, completed, best_acc, best_epoch = [], 0, -1.0, 0
    best_model = None
    successful_updates = 0

    if last_path.exists():
        checkpoint = load_checkpoint(last_path)
        saved_cfg = Config(**checkpoint['config'])
        if identity_config(saved_cfg) != identity_config(cfg):
            raise RuntimeError('Training settings changed; create a new experiment.')
        if checkpoint['epoch'] > epochs:
            raise ValueError('Epoch target cannot be smaller than completed training.')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        history, completed = checkpoint['history'], checkpoint['epoch']
        best_acc, best_epoch = checkpoint['best_acc'], checkpoint['best_epoch']
        best_model = checkpoint['best_model']
        successful_updates = checkpoint['successful_updates']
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
            u_loader = (epoch_loader(unlabeled_ds, cfg.unlabeled_batch_size, cfg, epoch_seed + 50000)
                        if unlabeled_ds is not None and len(unlabeled_ds) else None)
            u_iter = iter(u_loader) if u_loader is not None else None
            model.train()
            sum_l, sum_p, correct_l, seen_l = 0.0, 0.0, 0, 0
            seen_u, accepted, confidence_sum = 0, 0, 0.0
            accepted_unique = set()
            accepted_classes = np.zeros(10, dtype=np.int64)
            lr_values = []
            skipped_updates = 0
            for x_l, y_l in labelled_loader:
                if successful_updates < cfg.warmup_epochs * cfg.steps_per_epoch:
                    for group in optimizer.param_groups:
                        group['lr'] = warmup_lr(cfg, lr, successful_updates)
                lr_values.append(optimizer.param_groups[0]['lr'])
                x_l, y_l = x_l.to(device), y_l.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    if u_iter is not None:
                        x_weak, x_strong, positions = next(u_iter)
                        x_weak, x_strong = x_weak.to(device), x_strong.to(device)
                        # One mixed forward pass shares BatchNorm statistics.
                        logits = model(torch.cat([x_l, x_weak, x_strong]))
                        logits_l, logits_w, logits_s = logits.split([len(x_l), len(x_weak), len(x_strong)])
                        loss_p, mask, confidence, targets = fixmatch_loss(logits_w, logits_s, cfg.threshold)
                    else:
                        logits_l = model(x_l)
                        loss_p = logits_l.new_zeros(())
                    loss_l = F.cross_entropy(logits_l, y_l)
                    loss = loss_l + cfg.lambda_u * loss_p
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss at epoch {epoch}.')
                scaler.scale(loss).backward()
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    successful_updates += 1
                else:
                    skipped_updates += 1
                sum_l += loss_l.item()
                sum_p += loss_p.item()
                correct_l += (logits_l.argmax(1) == y_l).sum().item()
                seen_l += len(y_l)
                if u_iter is not None:
                    mask_cpu = mask.cpu().numpy()
                    accepted_unique.update(positions.numpy()[mask_cpu].tolist())
                    accepted_classes += np.bincount(targets.cpu().numpy()[mask_cpu], minlength=10)
                    accepted += int(mask.sum().item())
                    seen_u += len(mask)
                    confidence_sum += confidence.sum().item()
            val = evaluate(model, val_loader, device)
            if successful_updates >= cfg.warmup_epochs * cfg.steps_per_epoch:
                scheduler.step(val['acc'])
            if val['acc'] > best_acc:
                best_acc, best_epoch = val['acc'], epoch
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            row = dict(epoch=epoch, lr=float(np.mean(lr_values)),
                       lr_first=lr_values[0], lr_last=lr_values[-1],
                       successful_updates=successful_updates, skipped_updates=skipped_updates,
                       best_epoch=best_epoch,
                       epochs_since_best=epoch - best_epoch,
                       train_loss=sum_l / cfg.steps_per_epoch,
                       unsupervised_loss=sum_p / cfg.steps_per_epoch,
                       mask_ratio=accepted / seen_u if seen_u else 0.0,
                       accepted_examples=accepted, sampled_unlabeled=seen_u,
                       accepted_unique=len(accepted_unique),
                       mean_confidence=confidence_sum / seen_u if seen_u else 0.0,
                       train_acc=correct_l / seen_l, val_acc=val['acc'], val_loss=val['loss'],
                       best_val_acc=best_acc, seconds=time.perf_counter() - start)
            row.update({f'accepted_{name}': int(accepted_classes[c]) for c, name in enumerate(CLASSES)})
            history.append(row)
            # last.pt is the authoritative transaction: history + best + optimizer.
            atomic_torch(last_path, dict(
                model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                epoch=epoch, history=history, best_model=best_model,
                best_acc=best_acc, best_epoch=best_epoch,
                config=asdict(cfg), seed=seed,
                successful_updates=successful_updates,
            ))
            atomic_torch(stage_dir / 'best.pt', dict(model=best_model, epoch=best_epoch, val_acc=best_acc))
            save_csv(stage_dir / 'history.csv', history)
            for tag, key in [('train/loss_labelled', 'train_loss'), ('train/loss_unsupervised', 'unsupervised_loss'),
                             ('unlabeled/mask_ratio', 'mask_ratio'), ('unlabeled/accepted_unique', 'accepted_unique'),
                             ('unlabeled/accepted_examples', 'accepted_examples'),
                             ('unlabeled/mean_confidence', 'mean_confidence'),
                             ('train/accuracy_labelled', 'train_acc'), ('val/accuracy', 'val_acc'),
                             ('val/loss', 'val_loss'), ('val/best_accuracy', 'best_val_acc'),
                             ('val/epochs_since_best', 'epochs_since_best'),
                             ('optimizer/lr', 'lr'), ('optimizer/skipped_updates', 'skipped_updates'),
                             ('time/epoch_seconds', 'seconds')]:
                writer.add_scalar(tag, row[key], epoch)
            for name in CLASSES:
                writer.add_scalar(f'unlabeled/accepted_class/{name}', row[f'accepted_{name}'], epoch)
            writer.flush()
            print(f'{stage_dir.name}: epoch {epoch}/{epochs}, val={val["acc"]:.3f}, '
                  f'best={best_acc:.3f} @ {best_epoch}, lr={row["lr"]:.2g}, mask={row["mask_ratio"]:.2%}, '
                  f'unique accepted={len(accepted_unique)}, {row["seconds"]:.1f}s', flush=True)
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                break
    finally:
        writer.close()
    return dict(best_val_acc=best_acc, best_epoch=best_epoch, epochs=history[-1]['epoch'],
                train_seconds=sum(r['seconds'] for r in history))


def select_unlabeled_pools(total, counts, seed):
    """Random nested pools, independent of model predictions and unknown classes."""
    if not counts or min(counts) < 0 or max(counts) > total:
        raise ValueError('Requested pool size exceeds available images.')
    ordering = np.random.default_rng(seed + 5000).permutation(total)
    return {n: np.sort(ordering[:n]) for n in counts}


def create_experiment(cfg, drive_root):
    import platform
    import torchvision
    cfg.validate()
    source = Path(__file__).read_text(encoding='utf-8')
    signature = dict(config=identity_config(cfg), code_sha256=hashlib.sha256(source.encode()).hexdigest())
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    root = Path(drive_root) / f'cifar100_resnet32_fixmatch_{digest}'
    root.mkdir(parents=True, exist_ok=True)
    record_epoch_target(cfg, root)
    atomic_json(root / 'config.json', signature)
    atomic_json(root / 'pretraining.json', dict(
        dataset='CIFAR-100', weights_url=PRETRAINED_URL,
        architecture_revision=ARCHITECTURE_REVISION,
        replaced_head='100 -> 10; randomly initialized',
        mean=MEAN, std=STD, input_size=96,
        source='https://github.com/chenyaofo/pytorch-cifar-models',
        normalization_source='https://github.com/chenyaofo/image-classification-codebase/blob/master/conf/cifar100.conf'))
    (root / 'stl10_cifar100_fixmatch.py').write_text(source, encoding='utf-8')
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
            '# Гіпотеза: кількість нерозмічених зображень у FixMatch\n\n'
            'Записано до запуску. Очікуємо: більший пул нерозмічених зображень '
            'покращить узагальнення завдяки різноманітності й узгодженості аугментацій. '
            'Конкурентна гіпотеза: сторонні категорії та впевнені помилки обмежать користь.\n\n'
            f'ResNet-32 pretrained на CIFAR-100; {cfg.labels_per_class} справжніх міток на клас. '
            'Спільний baseline-checkpoint, обраний лише за validation. '
            f'Вкладені випадкові пули U: {list(cfg.unlabeled_counts)}; без відбору за класом. '
            'Поточна модель створює псевдомітки на weak-view кожного кроку; '
            f'confidence >= {cfg.threshold} дозволяє loss на strong-view. '
            'Градієнт через псевдомітки вимкнений; loss усереднюється по всьому U-батчу. '
            'Кожна гілка стартує з baseline, має однакові кроки, правила scheduler та вагу unsupervised-loss. '
            '0 — контроль додаткового донавчання. Це одна серія експериментів.\n\n'
            'Порівнюємо test accuracy checkpoint, обраного на validation, '
            'з початковим baseline та контролем 0. Також логуємо validation curves, '
            'mask_ratio, кількість прийнятих прикладів і унікальних зображень за епоху, '
            'упевненість, розподіл прийнятих псевдоміток за класами та час. '
            'У official unlabeled немає справжніх міток: pseudo accuracy невідома.\n\n'
            'Обмеження: це FixMatch після supervised warm-start, не точне відтворення '
            'оригінального протоколу (CIFAR-100 ResNet-32, RandAugment + RandomErasing, без EMA). '
            'Псевдомітки й їхня кількість змінюються з моделлю; '
            'один seed — попередній результат. Для висновків повторити на кількох seeds. '
            'Порівняння рахує однакові optimizer updates, не однаковий GPU-час. '
            f'Validation використовує додаткові {cfg.val_per_class * 10} справжніх міток.\n\n'
            'Warm-up лінійний за успішними optimizer updates, потім ReduceLROnPlateau '
            'за validation accuracy. Правило scheduler однакове, фактичні LR можуть різнитися. '
            'Фіксований baseline не продовжується після старту гілок. Донавчання всіх гілок '
            'можна продовжити однаково до більшої кількості епох до фінального test. '
            'Немає early stopping: кожна гілка завершує весь бюджет, best.pt зберігається окремо. '
            'Змінили також архітектуру й ініціалізацію; ця серія не ізолює ефект самого warm-up.\n\n'
            '## Result\nЗаповнити після запуску з summary.csv.\n\n'
            '## Conclusion\nЗаповнити після аналізу результатів.\n', encoding='utf-8')
    print(f'Experiment folder: {root}')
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
    manifest = json.loads((Path(root) / 'config.json').read_text(encoding='utf-8'))
    normalized = json.loads(json.dumps(identity_config(cfg)))
    # read_text() normalizes newlines, as does create_experiment().
    source_hash = hashlib.sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest()
    if manifest['config'] != normalized or manifest['code_sha256'] != source_hash:
        raise RuntimeError('Config or code changed. Rerun create_experiment() for a new folder.')


def run_experiment(cfg, experiment_root, data_root, allow_cpu=False):
    cfg.validate()
    validate_experiment(cfg, experiment_root)
    record_epoch_target(cfg, experiment_root)
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError('Choose a GPU runtime in Colab before starting training.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths, y, _ = prepare_data(data_root)
    train_tf, eval_tf = make_transforms()
    root = Path(experiment_root)
    # An extension or interrupted run must not keep an old "complete" marker.
    (root / 'training_complete.json').unlink(missing_ok=True)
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
        base_row = dict(seed=seed, stage='baseline', n_unlabeled=0, **metrics)
        summary.append(base_row)
        save_csv(root / 'validation_summary.csv', summary)
        baseline_checkpoint = base_dir / 'best.pt'
        total_u = paths['unlabeled'].stat().st_size // (3 * 96 * 96)
        selections = select_unlabeled_pools(total_u, cfg.unlabeled_counts, seed)
        for n, selected in selections.items():
            stage_dir = seed_root / f'fixmatch_{n:05d}'
            stage_dir.mkdir(exist_ok=True)
            selection = dict(n_unlabeled=n, indices=selected.tolist(), strategy='random_nested',
                             initial_checkpoint=str(baseline_checkpoint.relative_to(root)))
            atomic_json(stage_dir / 'selection.json', selection)
            unlabeled_ds = (UnlabeledViews(paths['unlabeled'], selected, train_tf, strong_transform())
                            if n else None)
            metrics = train_stage(cfg, seed, stage_dir, labelled_ds, val_ds, device,
                                  initial_checkpoint=baseline_checkpoint, unlabeled_ds=unlabeled_ds)
            with SummaryWriter(str(stage_dir / 'tensorboard')) as writer:
                writer.add_scalar('unlabeled/pool_size', n, 0)
            summary.append(dict(seed=seed, stage='finetune', n_unlabeled=n, **metrics))
            save_csv(root / 'validation_summary.csv', summary)
    atomic_json(root / 'training_complete.json', dict(config=asdict(cfg), stages=len(summary)))
    return summary


def final_evaluation(cfg, experiment_root, data_root):
    """Evaluate the fixed list of best-validation checkpoints after ALL training."""
    root = Path(experiment_root)
    if not (root / 'training_complete.json').exists():
        raise RuntimeError('Finish all training branches before looking at test metrics.')
    validate_experiment(cfg, root)
    complete = json.loads((root / 'training_complete.json').read_text(encoding='utf-8'))
    if complete['config'] != json.loads(json.dumps(asdict(cfg))):
        raise RuntimeError('Finish all training branches at the new epoch target before test.')
    for seed in cfg.seeds:
        stages = [('baseline', cfg.baseline_epochs)] + [
            (f'fixmatch_{n:05d}', cfg.finetune_epochs) for n in cfg.unlabeled_counts]
        for name, expected in stages:
            last = root / f'seed_{seed}' / name / 'last.pt'
            if not last.exists() or load_checkpoint(last)['epoch'] != expected:
                raise RuntimeError('Finish all training branches at equal budgets before test.')
    atomic_json(root / 'test_started.json', dict(config=asdict(cfg)))
    paths, _, y_test = prepare_data(data_root)
    _, eval_tf = make_transforms()
    ds = BinaryImages(paths['test'], np.arange(len(y_test)), y_test, eval_tf)
    loader = evaluation_loader(ds, cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    with (root / 'validation_summary.csv').open(encoding='utf-8', newline='') as stream:
        validation_rows = list(csv.DictReader(stream))
    for row in validation_rows:
        seed, n = int(row['seed']), int(row['n_unlabeled'])
        directory = root / f'seed_{seed}' / ('baseline' if row['stage'] == 'baseline' else f'fixmatch_{n:05d}')
        metric_path = directory / 'test_metrics.json'
        if metric_path.exists():
            test_metrics = json.loads(metric_path.read_text(encoding='utf-8'))
        else:
            model = make_model(pretrained=False).to(device)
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
                       and int(r['n_unlabeled']) == 0)
        for row in rows:
            if int(row['seed']) == seed:
                row['gain_vs_baseline_pp'] = 100 * (row['test_acc'] - baseline)
                row['gain_vs_control_pp'] = 100 * (row['test_acc'] - control)
    save_csv(root / 'summary.csv', rows)
    return rows
