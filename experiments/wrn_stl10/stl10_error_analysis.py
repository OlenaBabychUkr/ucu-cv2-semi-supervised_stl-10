"""Post-training STL10 analysis. Taxonomy and interpretation require human review."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib.pyplot as plt

import stl10_consistency as experiment


CATEGORIES = {
    'ambiguous_label': 'Неоднозначна мітка / кілька можливих об’єктів',
    'look_alike': 'Візуально схожі класи',
    'image_quality': 'Розмиття, низька якість, освітлення',
    'occlusion_small_object': 'Перекритий або малий об’єкт',
    'background_context': 'Ймовірна плутанина через фон / контекст',
    'other_uncertain': 'Інше / причина незрозуміла',
}


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def choose_checkpoint(rows, seed):
    """Select using CLEAN validation only; never select a favorable test score or seed."""
    candidates = [r for r in rows if int(r['seed']) == seed
                  and r.get('checkpoint_selection', 'clean_validation') == 'clean_validation'
                  and Path(r['checkpoint']).name == 'best.pt']
    if not candidates:
        raise ValueError(f'No clean-validation candidates for seed {seed}.')
    if any(not np.isfinite(float(r['best_val_acc'])) for r in candidates):
        raise ValueError('Nonfinite validation score.')
    # Stable tie: baseline/control first as saved in validation_summary.csv.
    return max(candidates, key=lambda r: float(r['best_val_acc']))


def confusion_matrix(truth, prediction, n_classes=10):
    truth, prediction = np.asarray(truth, dtype=int), np.asarray(prediction, dtype=int)
    if truth.shape != prediction.shape or truth.ndim != 1:
        raise ValueError('Expected aligned one-dimensional labels and predictions.')
    if np.any((truth < 0) | (truth >= n_classes) | (prediction < 0) | (prediction >= n_classes)):
        raise ValueError('Class outside supported range.')
    return np.bincount(n_classes*truth+prediction, minlength=n_classes**2).reshape(n_classes, n_classes)


def plot_confusion(analysis):
    counts = confusion_matrix(analysis['truth'], analysis['pred'])
    normalized = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    folder = analysis['folder']
    for name, matrix in [('confusion_counts', counts), ('confusion_normalized', normalized)]:
        experiment.save_csv(folder/f'{name}.csv', [dict(true_class=label, **dict(zip(experiment.CLASSES, row.tolist())))
                                                  for label, row in zip(experiment.CLASSES, matrix)])
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, matrix, title in zip(axes, (counts, normalized), ('Counts', 'Recall by true class')):
        im = ax.imshow(matrix, cmap='Blues')
        fig.colorbar(im, ax=ax, fraction=.046)
        ax.set(xticks=range(10), yticks=range(10), xticklabels=experiment.CLASSES,
               yticklabels=experiment.CLASSES, xlabel='Predicted', ylabel='True', title=title)
        plt.setp(ax.get_xticklabels(), rotation=60, ha='right')
        for i in range(10):
            for j in range(10):
                text = str(int(matrix[i, j])) if title == 'Counts' else f'{matrix[i, j]:.2f}'
                ax.text(j, i, text, ha='center', va='center', fontsize=7,
                        color='white' if matrix[i, j] > matrix.max()/2 else 'black')
    fig.tight_layout()
    fig.savefig(folder/'confusion_matrix.png', dpi=160)
    return fig


def show_examples(analysis, indices, filename=None):
    indices = list(indices)
    if not indices:
        return None
    fig, axes = plt.subplots((len(indices)+3)//4, 4, figsize=(14, 3.4*((len(indices)+3)//4)), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, index in zip(axes.flat, indices):
        t, p = int(analysis['truth'][index]), int(analysis['pred'][index])
        ax.imshow(analysis['dataset'].image_at(index))
        ax.set_title(f'#{index} true: {experiment.CLASSES[t]}\npred: {experiment.CLASSES[p]} '
                     f'({analysis["probs"][index, p]:.1%})', fontsize=9)
    fig.tight_layout()
    if filename:
        fig.savefig(analysis['folder']/filename, dpi=140)
    return fig


def typical_errors(analysis, pairs=4, per_pair=2):
    cm = confusion_matrix(analysis['truth'], analysis['pred'])
    np.fill_diagonal(cm, 0)
    selected = []
    for flat in np.argsort(-cm, axis=None, kind='stable')[:pairs]:
        t, p = np.unravel_index(flat, cm.shape)
        if cm[t, p] == 0:
            continue
        ids = np.flatnonzero((analysis['truth'] == t) & (analysis['pred'] == p))
        # Reproducible examples of common confusions, not a representative error sample.
        selected.extend(ids[:per_pair].tolist())
    show_examples(analysis, selected, 'typical_errors.png')
    experiment.atomic_json(analysis['folder']/'typical_errors.json', dict(indices=selected,
                           selection='First test indices from most frequent off-diagonal confusion pairs'))
    return selected


def prepare_taxonomy(analysis, sample_size=50, sample_seed=2026):
    if sample_size < 50:
        raise ValueError('The assignment requires at least 50 errors.')
    errors = np.flatnonzero(analysis['truth'] != analysis['pred'])
    if len(errors) < sample_size:
        raise ValueError(f'Only {len(errors)} errors: cannot claim a {sample_size}-error taxonomy.')
    ids = np.sort(np.random.default_rng(sample_seed).choice(errors, sample_size, replace=False))
    manifest = dict(selection=analysis['selection'], sample_seed=sample_seed,
                    sample_size=sample_size, indices=ids.tolist())
    folder = analysis['folder']
    path, signature = folder/'error_taxonomy.csv', folder/'taxonomy_sample.json'
    if signature.exists():
        if json.loads(signature.read_text(encoding='utf-8')) != manifest:
            raise RuntimeError('Taxonomy sample/model changed. Use a different analysis folder.')
        if not path.exists():
            raise RuntimeError('Existing taxonomy manifest has no annotations CSV.')
        rows = read_csv(path)
        if [int(r['test_index']) for r in rows] != ids.tolist():
            raise RuntimeError('Taxonomy indices do not match its saved sample.')
        for r in rows:
            i = int(r['test_index'])
            if int(r['true_id']) != analysis['truth'][i] or int(r['pred_id']) != analysis['pred'][i]:
                raise RuntimeError('Taxonomy labels do not match the selected model.')
        return rows
    if path.exists():
        raise RuntimeError('Annotations exist without provenance; refusing to overwrite.')
    rows = [dict(test_index=int(i), true_id=int(analysis['truth'][i]), pred_id=int(analysis['pred'][i]),
                 true_class=experiment.CLASSES[analysis['truth'][i]],
                 predicted_class=experiment.CLASSES[analysis['pred'][i]],
                 confidence=float(analysis['probs'][i, analysis['pred'][i]]), category='', note='') for i in ids]
    experiment.save_csv(path, rows)
    experiment.atomic_json(signature, manifest)
    for start in range(0, len(ids), 12):
        fig = show_examples(analysis, ids[start:start+12], f'taxonomy_page_{start//12+1:02d}.png')
        plt.close(fig)
    return rows


def taxonomy_counts(analysis, require_complete=True):
    folder = analysis['folder']
    manifest = json.loads((folder/'taxonomy_sample.json').read_text(encoding='utf-8'))
    rows = prepare_taxonomy(analysis, manifest['sample_size'], manifest['sample_seed'])
    if any(r['category'] not in ('', *CATEGORIES) for r in rows):
        raise ValueError('Unknown category. Use one of the documented primary categories.')
    completed = [r for r in rows if r['category']]
    if require_complete and (len(completed) < 50 or len(completed) != len(rows)):
        raise ValueError(f'Annotated {len(completed)}/{len(rows)}. Review every sampled error (at least 50).')
    counts = [dict(category=k, description=v, count=sum(r['category'] == k for r in completed),
                   fraction_of_annotated=sum(r['category'] == k for r in completed)/len(completed) if completed else 0)
              for k, v in CATEGORIES.items()]
    experiment.save_csv(folder/'taxonomy_counts.csv', counts)
    experiment.atomic_json(folder/'taxonomy_status.json', dict(annotated=len(completed), sampled=len(rows),
                           complete=len(completed) == len(rows) and len(completed) >= 50))
    return counts


def annotation_widget(analysis):
    """One primary category per error; save to Drive immediately, preserve on reconnect."""
    import ipywidgets as widgets
    from IPython.display import display, clear_output
    folder = analysis['folder']
    rows = read_csv(folder/'error_taxonomy.csv')
    # Verify provenance before editing.
    taxonomy_counts(analysis, require_complete=False)
    first = next((i for i, r in enumerate(rows) if not r['category']), 0)
    position = widgets.IntSlider(value=first, min=0, max=len(rows)-1, description='Error', continuous_update=False)
    category = widgets.Dropdown(options=[('— Обери після перегляду —', '')] +
                               [(v, k) for k, v in CATEGORIES.items()], layout=widgets.Layout(width='95%'))
    note = widgets.Textarea(description='Нотатка', layout=widgets.Layout(width='95%'))
    save = widgets.Button(description='Зберегти → далі', button_style='success')
    output, status = widgets.Output(), widgets.HTML()

    def render(change=None):
        row = rows[position.value]
        category.value, note.value = row['category'], row['note']
        status.value = f'Розмічено {sum(bool(r["category"]) for r in rows)}/{len(rows)}. Перед переходом збережи.'
        with output:
            clear_output(wait=True)
            fig = show_examples(analysis, [int(row['test_index'])])
            display(fig)
            plt.close(fig)

    def commit(_):
        if not category.value:
            status.value = 'Спочатку обери категорію.'
            return
        rows[position.value].update(category=category.value, note=note.value.strip())
        experiment.save_csv(folder/'error_taxonomy.csv', rows)
        if position.value < len(rows)-1:
            position.value += 1
        else:
            render()

    position.observe(render, names='value')
    save.on_click(commit)
    render()
    display(widgets.VBox([status, position, output, category, note, save]))


def gradcam(model, x, target_class, layer=None):
    """Grad-CAM of target logit, with no weight/buffer updates and no lingering hooks."""
    layer = layer if layer is not None else model.blocks[-1].conv2
    activation = []
    hook = layer.register_forward_hook(lambda module, inputs, output: activation.append(output))
    try:
        with experiment.evaluation_mode(model), torch.enable_grad():
            logits = model(x.detach().float().requires_grad_(True))
            features = activation[0]
            gradient, = torch.autograd.grad(logits[:, target_class].sum(), features)
            cam = (gradient.mean((2, 3), keepdim=True)*features).sum(1, keepdim=True).relu()
            cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)
            maximum = cam.flatten(1).amax(1).view(-1, 1, 1, 1)
            cam = cam / maximum.clamp_min(1e-12)
            return cam[:, 0].detach().cpu().numpy()
    finally:
        hook.remove()


def plot_gradcams(analysis, per_kind=3):
    correct = np.flatnonzero(analysis['truth'] == analysis['pred'])[:per_kind]
    wrong = np.flatnonzero(analysis['truth'] != analysis['pred'])[:per_kind]
    ids = np.concatenate([correct, wrong])
    if len(ids) == 0:
        raise ValueError('Empty evaluation dataset.')
    fig, axes = plt.subplots(len(ids), 3, figsize=(10, 3*len(ids)), squeeze=False)
    model, device = analysis['model'], next(analysis['model'].parameters()).device
    records = []
    for row, i in enumerate(ids):
        raw = analysis['dataset'].image_at(int(i))
        x, _ = analysis['dataset'][int(i)]
        t, p = int(analysis['truth'][i]), int(analysis['pred'][i])
        axes[row, 0].imshow(raw)
        axes[row, 0].set_title(f'#{i}: {"correct" if t == p else "wrong"}\ntrue: {experiment.CLASSES[t]}')
        for col, target in ((1, p), (2, t)):
            cam = gradcam(model, x.unsqueeze(0).to(device), target)[0]
            axes[row, col].imshow(raw)
            axes[row, col].imshow(cam, cmap='jet', alpha=.4, vmin=0, vmax=1)
            axes[row, col].set_title(f'{"Predicted" if col == 1 else "True"} target: {experiment.CLASSES[target]}'
                                     + ('\nzero positive CAM' if not cam.any() else ''))
            records.append(dict(test_index=int(i), target_class=target, zero_cam=not bool(cam.any())))
        for ax in axes[row]:
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(analysis['folder']/'gradcam_correct_wrong.png', dpi=150)
    experiment.atomic_json(analysis['folder']/'gradcam_examples.json', dict(examples=records,
                           layer='blocks[-1].conv2', selection='First indices, correct and wrong separately'))
    return fig


def run_analysis(cfg, run_dir, data_root, seed=None, sample_size=50):
    """Call only after freezing the training protocol; final_evaluation enforces completion."""
    root = Path(run_dir)
    seed = int(cfg.seeds[0] if seed is None else seed)
    row = choose_checkpoint(read_csv(root/'validation_summary.csv'), seed)
    checkpoint = root/row['checkpoint']
    selected = experiment.load_checkpoint(checkpoint)
    if not np.isclose(float(row['best_val_acc']), float(selected['val_acc']), atol=1e-8):
        raise ValueError('Validation table/checkpoint mismatch.')
    # Freeze choice BEFORE accessing test. This may legitimately select baseline/control.
    selection = dict(seed=seed, stage=row['stage'], checkpoint=row['checkpoint'],
                     checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                     best_val_acc=float(row['best_val_acc']), best_epoch=int(selected['epoch']),
                     selection_metric='clean validation accuracy; fixed seed; stable ties')
    experiment.final_evaluation(cfg, root, data_root)
    paths, _, truth = experiment.prepare_data(data_root)
    _, transform = experiment.make_transforms()
    dataset = experiment.BinaryImages(paths['test'], np.arange(len(truth)), truth, transform)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = experiment.make_model().to(device)
    model.load_state_dict(selected['model'])
    metrics, probs, evaluated_truth = experiment.evaluate(model, experiment.evaluation_loader(dataset, cfg),
                                                         device, return_predictions=True)
    if not np.array_equal(evaluated_truth, truth):
        raise RuntimeError('Test prediction ordering changed.')
    # Stable across hardware's tiny floating-point differences; annotation identity
    # depends on the checkpoint, true labels and predicted classes, not probability bytes.
    selection['predictions_sha256'] = hashlib.sha256(
        probs.argmax(1).astype('<i8').tobytes()+np.asarray(truth, dtype='<i8').tobytes()).hexdigest()
    folder = root/f'error_analysis_seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/'selection.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != selection:
        raise RuntimeError('Selected model/predictions changed; preserve annotations in another folder.')
    experiment.atomic_json(manifest, selection)
    np.savez_compressed(folder/'predictions.npz', probabilities=probs, labels=truth, test_indices=np.arange(len(truth)))
    analysis = dict(folder=folder, model=model, dataset=dataset, truth=np.asarray(truth),
                    probs=probs, pred=probs.argmax(1), selection=selection)
    experiment.atomic_json(folder/'metrics.json', dict(**metrics, errors=int((analysis['pred'] != truth).sum()),
                           n_test=len(truth)))
    plot_confusion(analysis)
    typical_errors(analysis)
    prepare_taxonomy(analysis, sample_size)
    plot_gradcams(analysis)
    plt.show()
    print('Selected by validation:', row['stage'], '| test accuracy:', metrics['acc'], '| saved:', folder)
    return analysis


def save_interpretation(analysis, unexpected_result, explanation, evidence, limitations):
    """Human conclusions: do not invent error causes or claim the experiment succeeded."""
    values = dict(unexpected_result=unexpected_result, explanation=explanation, evidence=evidence,
                  limitations=limitations)
    if any(not str(v).strip() for v in values.values()):
        raise ValueError('Fill the observed result, evidence, proposed explanation and limitations.')
    counts = taxonomy_counts(analysis, require_complete=True)
    experiment.atomic_json(analysis['folder']/'interpretation.json', dict(**values,
                           selection=analysis['selection'], taxonomy_counts=counts,
                           explanation_status='Human hypothesis, not a demonstrated causal mechanism'))
    return analysis['folder']/'interpretation.json'
