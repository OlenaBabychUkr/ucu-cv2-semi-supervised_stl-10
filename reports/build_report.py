"""Extract measured notebook outputs and render the short report; standard library only."""
import argparse
import base64
import csv
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.rows, self.row, self.value = [], None, None, None

    def handle_starttag(self, tag, attrs):
        if tag == 'table':
            self.rows = []
        elif tag == 'tr' and self.rows is not None:
            self.row = []
        elif tag in ('th', 'td') and self.row is not None:
            self.value = []

    def handle_data(self, data):
        if self.value is not None:
            self.value.append(data)

    def handle_endtag(self, tag):
        if tag in ('th', 'td') and self.value is not None:
            self.row.append(''.join(self.value).strip())
            self.value = None
        elif tag == 'tr' and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag == 'table' and self.rows is not None:
            if self.rows:
                header, *rows = self.rows
                if header and header[0] == '':
                    header, rows = header[1:], [r[1:] for r in rows]
                self.tables.append(dict(columns=header, rows=[dict(zip(header, r)) for r in rows if len(r) == len(header)]))
            self.rows = None


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def extract():
    evidence, figures = ROOT/'evidence', ROOT/'figures'
    figures.mkdir(exist_ok=True)
    all_outputs = {}
    for path in sorted((evidence/'notebooks').glob('*.ipynb')):
        raw = path.read_bytes()
        nb = json.loads(raw)
        tables, streams, errors = [], [], []
        for cell_number, cell in enumerate(nb['cells'], 1):
            for output_number, output in enumerate(cell.get('outputs', [])):
                data = output.get('data', {})
                if 'text/html' in data:
                    parser = Tables()
                    parser.feed(''.join(data['text/html']))
                    for table in parser.tables:
                        tables.append(dict(cell=cell_number, output=output_number, **table))
                if 'text' in output:
                    streams.append(dict(cell=cell_number, text=''.join(output['text'])))
                if output.get('output_type') == 'error':
                    errors.append(dict(cell=cell_number, name=output.get('ename'), message=output.get('evalue')))
        all_outputs[path.name] = dict(sha256=hashlib.sha256(raw).hexdigest(), tables=tables, streams=streams, errors=errors)
    write_json(evidence/'extracted_outputs.json', all_outputs)

    def pick(filename, columns):
        candidates = [t for t in all_outputs[filename]['tables'] if set(columns) <= set(t['columns'])]
        if not candidates:
            raise ValueError(f'Missing measured table: {filename}, {columns}')
        # Last executed display of the requested full table; explicit epoch filtering below.
        return candidates[-1]

    measurements = []
    for name, label, protocol in [
        ('fixmatch_warmup_completed.ipynb', 'fixmatch_warmup', '100+100'),
        ('vat_legacy_completed.ipynb', 'vat_before_bn_fix', '100+100'),
        ('ict_legacy_completed.ipynb', 'ict_legacy', '100+100'),
        ('adversarial_completed.ipynb', 'adversarial_dual_selection', '100+100'),
        ('pseudolabels_completed.ipynb', 'fixed_pseudolabels', '30+10'),
        ('fixmatch_short_completed.ipynb', 'fixmatch_short', '30+10'),
    ]:
        test = pick(name, ['stage', 'test_acc', 'gain_vs_control_pp'])
        validation_tables = [t for t in all_outputs[name]['tables'] if {'stage', 'best_val_acc', 'epochs'} <= set(t['columns'])]
        validation = max(validation_tables, key=lambda t: (sum(int(r['epochs']) for r in t['rows']), t['cell']))
        def key(r):
            return (r['seed'], r['stage'], r.get('n_unlabeled', r.get('n_pseudo', '0')))
        val_by_key = {key(r): r for r in validation['rows']}
        for r in test['rows']:
            v = val_by_key.get(key(r), {})
            if name == 'adversarial_completed.ipynb':
                v = next((v for v in validation['rows'] if v['stage'] == r['stage'] and v['seed'] == r['seed']), {})
            record = dict(experiment=label, protocol=protocol, seed=int(r['seed']), stage=r['stage'],
                          n_unlabeled=int(r.get('n_unlabeled', r.get('n_pseudo', v.get('n_unlabeled', 0)))),
                          selection=r.get('checkpoint_selection', 'clean_validation'),
                          val_acc=float(r.get('best_val_acc', v.get('best_val_acc', 'nan'))),
                          test_acc=float(r['test_acc']), test_fgsm_acc=float(r['test_fgsm_acc']) if 'test_fgsm_acc' in r else None,
                          gain_vs_control_pp=float(r['gain_vs_control_pp']),
                          best_epoch=int(r.get('best_epoch', v.get('best_epoch', '0'))),
                          source=f'notebooks/{name}', source_sha256=all_outputs[name]['sha256'],
                          test_cell=test['cell'], validation_cell=validation['cell'])
            measurements.append(record)
    combined_name = 'notebooke1cb249647.ipynb'
    combined_source = all_outputs[combined_name]
    combined_val = pick(combined_name, ['seed', 'stage', 'best_val_acc', 'epochs', 'train_seconds'])
    finalized = pick(combined_name, ['stage', 'epochs', 'planned_epochs', 'stopped_early'])
    freeze_rows = {r['stage']: r for r in finalized['rows']}
    history = []
    control_test = None
    for stream in combined_source['streams']:
        for match in re.finditer(r'^(baseline|control(?:_\d+)?|combined_\d+): (\d+)/(\d+), val=([0-9.]+), best=([0-9.]+) @ (\d+), ([^\n]+)', stream['text'], re.M):
            stage, epoch, planned, val, best, best_epoch, tail = match.groups()
            row = dict(stage='control' if stage.startswith('control') else stage, printed_stage=stage,
                       epoch=int(epoch), planned_epochs=int(planned), val_acc=float(val),
                       best_val_acc=float(best), best_epoch=int(best_epoch), source_cell=stream['cell'])
            for key, pattern in [('lr_logged', r'lr=([0-9.eE+-]+)'),
                                 ('regularizer_loss', r'reg=([0-9.eE+-]+)'),
                                 ('teacher_val_acc', r'teacher_val=([0-9.]+)')]:
                found = re.search(pattern, tail)
                row[key] = float(found[1]) if found else None
            history.append(row)
        match = re.search(r'Selected by validation: control \| test accuracy: ([0-9.]+)', stream['text'])
        if match:
            control_test = dict(value=float(match[1]), source_cell=stream['cell'])
    assert control_test is not None
    latest = {r['stage']: r for r in history}
    for row in combined_val['rows']:
        frozen = freeze_rows[row['stage']]
        log = latest[row['stage']]
        assert int(row['epochs']) == int(frozen['epochs']) == log['epoch']
        measurements.append(dict(experiment='combined_kaggle_stopped_49', protocol='baseline100/control100/combined49',
            seed=int(row['seed']), stage=row['stage'], n_unlabeled=int(row['n_unlabeled']), selection='clean_validation',
            val_acc=float(row['best_val_acc']), test_acc=control_test['value'] if row['stage']=='control' else None,
            test_fgsm_acc=None, gain_vs_control_pp=0.0 if row['stage']=='control' else None,
            best_epoch=int(row['best_epoch']), source=f'notebooks/{combined_name}',
            source_sha256=combined_source['sha256'], test_cell=control_test['source_cell'] if row['stage']=='control' else None,
            validation_cell=combined_val['cell'], epochs=int(frozen['epochs']), planned_epochs=int(frozen['planned_epochs']),
            stopped_early=frozen['stopped_early']=='True', last_val_acc=log['val_acc'], teacher_last_val_acc=log['teacher_val_acc'],
            train_seconds=float(row['train_seconds']),
            metric_status='control test printed in error-analysis log; other test metrics not displayed in this snapshot'))
    write_json(evidence/'combined_progress.json', dict(source=f'notebooks/{combined_name}',
        source_sha256=combined_source['sha256'], finalization_cell=finalized['cell'],
        history=history, finalization=finalized['rows'],
        precision='Epoch metrics are parsed from rounded printed logs, not original history.csv.',
        note='The displayed test cell failed before finalization; later error analysis succeeded after explicit early finalization. No combined test value is inferred.'))
    write_json(evidence/'results.json', measurements)
    with (evidence/'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in measurements for k in row)))
        writer.writeheader()
        writer.writerows(measurements)

    adversarial = json.loads((evidence/'notebooks/adversarial_completed.ipynb').read_text(encoding='utf-8'))
    image_cells = [(i, c) for i, c in enumerate(adversarial['cells'], 1)
                   if 'error_analysis.run_analysis(' in ''.join(c['source'])]
    if len(image_cells) != 1:
        raise ValueError('Expected exactly one executed error-analysis cell.')
    cell_number, cell = image_cells[0]
    pngs = [o['data']['image/png'] for o in cell.get('outputs', []) if 'image/png' in o.get('data', {})]
    if len(pngs) != 3:
        raise ValueError('Expected confusion matrix, typical errors and GradCAM.')
    for name, encoded in zip(['control_confusion.png', 'control_errors.png', 'control_gradcam.png'], pngs):
        (figures/name).write_bytes(base64.b64decode(''.join(encoded)))
    write_json(evidence/'figure_provenance.json', dict(source='notebooks/adversarial_completed.ipynb',
               source_sha256=all_outputs['adversarial_completed.ipynb']['sha256'], cell=cell_number,
               selected_stage='control', selection_evidence='Selected by validation: control | test accuracy: 0.50425',
               note='The earlier dynamics cell in this snapshot still displays 15 epochs; it is not the completed result.'))

    combined_nb = json.loads((evidence/'notebooks'/combined_name).read_text(encoding='utf-8'))
    combined_figures = []
    for cell_number, cell in enumerate(combined_nb['cells'], 1):
        source = ''.join(cell['source'])
        pngs = [o['data']['image/png'] for o in cell.get('outputs', []) if 'image/png' in o.get('data', {})]
        names = []
        if 'def plot_dynamics()' in source:
            names = ['combined_dynamics.png']
        elif "h[f'loss_{term}_weighted']" in source:
            names = ['combined_loss_components.png']
        elif 'error_analysis.run_analysis(' in source:
            names = ['combined_run_control_confusion.png', 'combined_run_control_errors.png', 'combined_run_control_gradcam.png']
        if names:
            assert len(pngs) == len(names), (cell_number, len(pngs), names)
            for name, encoded in zip(names, pngs):
                (figures/name).write_bytes(base64.b64decode(''.join(encoded)))
                combined_figures.append(dict(file=name, source_cell=cell_number,
                    selected_stage='control' if name.startswith('combined_run_control') else 'all displayed stages'))
    assert len(combined_figures) == 5
    write_json(evidence/'combined_figure_provenance.json', dict(source=f'notebooks/{combined_name}',
        source_sha256=combined_source['sha256'], figures=combined_figures,
        note='Error-analysis figures are for control, not the trained combined model.'))

    # Transcribed from the supplied count matrix and cross-checked against the notebook image.
    counts = [
        [544,50,38,14,5,14,5,1,88,41], [45,393,12,109,25,68,19,114,7,8],
        [44,22,502,15,2,17,15,3,49,131], [10,87,7,324,71,124,26,126,13,12],
        [8,80,6,124,276,71,83,123,8,21], [10,86,10,111,62,286,89,131,7,8],
        [14,37,21,51,81,133,376,52,9,26], [10,75,8,120,53,102,35,388,6,3],
        [115,22,51,13,2,12,5,0,521,59], [52,17,140,18,3,19,16,6,105,424],
    ]
    labels = ['airplane','bird','car','cat','deer','dog','horse','monkey','ship','truck']
    assert all(sum(row) == 800 for row in counts)
    correct = sum(counts[i][i] for i in range(10))
    control = next(r for r in measurements if r['experiment'] == 'adversarial_dual_selection' and r['stage'] == 'control')
    assert correct/8000 == control['test_acc'] == .50425
    write_json(evidence/'control_confusion_transcribed.json', dict(classes=labels, counts=counts, correct=correct,
               total=8000, errors=8000-correct, provenance='Manual transcription of figures/control_confusion.png; rows and accuracy checked.'))
    return measurements


def inline(text, destination, embed=False):
    tokens = []
    def stash(value):
        tokens.append(value)
        return f'\x00{len(tokens)-1}\x00'
    def asset(match):
        alt, target = match.groups()
        if embed:
            target = 'data:image/png;base64,'+base64.b64encode((ROOT/target).read_bytes()).decode()
        return stash(f'<img src="{html.escape(target, quote=True)}" alt="{html.escape(alt, quote=True)}">')
    text = re.sub(r'!\[([^]]*)\]\(([^)]+)\)', asset, text)
    def link(match):
        label, target = match.groups()
        if not re.match(r'https?://', target):
            target = Path(os.path.relpath(ROOT/target, destination.parent)).as_posix()
        return stash(f'<a href="{html.escape(target, quote=True)}">{html.escape(label)}</a>')
    text = re.sub(r'\[([^]]+)\]\(([^)]+)\)', link, text)
    text = re.sub(r'`([^`]+)`', lambda m: stash('<code>'+html.escape(m[1])+'</code>'), text)
    text = html.escape(text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', text)
    for i, token in enumerate(tokens):
        text = text.replace(f'\x00{i}\x00', token)
    return text


def render_report(destination):
    destination = Path(destination)
    lines = (ROOT/'STL10_REPORT.md').read_text(encoding='utf-8').splitlines()
    blocks, paragraph, items = [], [], []
    def flush():
        if paragraph:
            blocks.append('<p>'+inline(' '.join(paragraph), destination, True)+'</p>')
            paragraph.clear()
        if items:
            blocks.append('<ul>'+''.join('<li>'+inline(x, destination, True)+'</li>' for x in items)+'</ul>')
            items.clear()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line:
            flush()
        elif line.startswith('#'):
            flush()
            level = len(line)-len(line.lstrip('#'))
            blocks.append(f'<h{level}>'+inline(line[level:].strip(), destination, True)+f'</h{level}>')
        elif line.startswith('|'):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                parts = [p.strip() for p in lines[i].strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+', p) for p in parts):
                    rows.append(parts)
                i += 1
            blocks.append('<div class="table"><table>'+''.join('<tr>'+''.join(
                f'<{"th" if row == 0 else "td"}>'+inline(v,destination,True)+f'</{"th" if row == 0 else "td"}>'
                for v in cells)+'</tr>' for row,cells in enumerate(rows))+'</table></div>')
            continue
        elif line.startswith('- '):
            if paragraph:
                flush()
            items.append(line[2:])
        else:
            paragraph.append(line)
        i += 1
    flush()
    destination.write_text('''<!doctype html><html lang="uk"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>STL10 — звіт експериментів</title>
<style>body{font:16px/1.55 system-ui,sans-serif;max-width:1050px;margin:40px auto;padding:0 24px;color:#17232e}
h1,h2{line-height:1.2}h2{margin-top:2em}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-bottom:1px solid #ccd5dd;padding:8px;text-align:left}th{background:#edf2f6}.table{overflow-x:auto}
img{display:block;max-width:100%;height:auto;margin:20px auto}code{background:#f0f2f4;padding:2px 4px}
a{color:#1459a1}@page{size:A4;margin:14mm}
@media print{body{font-size:10pt;line-height:1.25;margin:0;padding:0;max-width:none}
h1{font-size:17pt;margin:0 0 12px}h2{font-size:12pt;margin:14px 0 6px;break-after:avoid}
p{margin:6px 0}table{font-size:9pt}th,td{padding:3px 5px}tr{break-inside:avoid}
.table{overflow:visible}img{max-height:24cm;object-fit:contain}}
</style><body>'''+ '\n'.join(blocks)+'</body></html>', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--standalone', type=Path)
    args = parser.parse_args()
    records = extract()
    render_report(ROOT/'STL10_REPORT.html')
    if args.standalone:
        render_report(args.standalone)
    print(f'Extracted {len(records)} measured rows; report and original notebook figures exported.')
