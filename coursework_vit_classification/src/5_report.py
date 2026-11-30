"""What: Tổng hợp báo cáo test A/B/C và demo che ảnh ViT.
Why: Trình bày metric có thể truy nguồn, không nhân bản pipeline đánh giá.
Which: final_protocol.json, metrics/predictions thực, ViT C best và CIFAR100 test.
When: Sau khi ba lượt 3_evaluate.py hoàn tất trên official test.
Where: outputs/final_report.json; pixel demo chỉ trong data/presentation_demo/.
How: Kiểm tra provenance, tái tính metric, đối chiếu cùng ID, infer C trên ảnh che.
"""
import gc
from datetime import datetime
import json

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.datasets import CIFAR100

from config import PROJECT, DATA_DIR
from data import evaluation_transform
from logger import guard_memory, read_checkpoint, save_json
from model import model_from_checkpoint


if __name__ == '__main__':
    output = PROJECT / 'outputs'
    protocol = json.loads((output / 'final_protocol.json').read_text(encoding='utf-8'))
    reports, predictions, sources = {}, {}, {}
    for exp, selected in protocol['checkpoints'].items():
        folder = output / 'runs' / selected['run']
        candidates = sorted((folder / 'evaluation').glob('test_best_*/metrics.json'),
                            key=lambda p: int(p.parent.name.rsplit('_', 1)[1]))
        if not candidates:
            raise RuntimeError(f'Missing test evaluation: {exp}')
        metric_path = candidates[-1]
        assert metric_path.stat().st_mtime >= datetime.fromisoformat(protocol['locked_at']).timestamp(), 'Evaluation predates final protocol lock'
        metric = json.loads(metric_path.read_text(encoding='utf-8'))
        rows = json.loads((metric_path.parent / 'predictions.json').read_text(encoding='utf-8'))
        assert metric['checkpoint_sha256'] == selected['sha256']
        assert metric['epoch'] == selected['epoch'] and metric['n'] == 10000
        assert metric['precision'] == 'FP32' and metric['device'] == 'cuda'
        assert len(rows) == 10000 and [r['id'] for r in rows] == list(range(10000))
        y = np.array([r['true'] for r in rows])
        scores = np.array([r['probabilities'] for r in rows])
        pred = scores.argmax(1)
        assert np.isfinite(scores).all() and np.allclose(scores.sum(1), 1, atol=1e-5)
        assert all(int(a) == r['pred'] for a, r in zip(pred, rows))
        assert np.isclose((pred == y).mean(), metric['accuracy'])
        assert np.isclose(np.mean([r['f1-score'] for r in metric['per_class']]), metric['macro_f1'])
        metric['macro_precision'] = float(np.mean([r['precision'] for r in metric['per_class']]))
        metric['macro_recall'] = float(np.mean([r['recall'] for r in metric['per_class']]))
        metric['end_to_end_images_per_second'] = metric['n'] / metric['evaluation_seconds']
        history = json.loads((folder / 'history.json').read_text(encoding='utf-8'))
        metric['training_epoch_seconds'] = sum(r['seconds'] for r in history)
        metric['training_timing_note'] = 'Recorded train+val epochs; hardware differs; excludes interrupted work and checkpoint IO.'
        matrix = np.array(metric['confusion_matrix'])
        assert matrix.sum() == 10000 and np.array_equal(matrix.sum(1), np.full(100, 100))
        pairs = [(int(matrix[i, j]), i, j) for i in range(100) for j in range(100) if i != j]
        metric['top_confusions'] = [dict(count=n, true=metric['classes'][i], pred=metric['classes'][j])
                                    for n, i, j in sorted(pairs, reverse=True)[:10]]
        metric.pop('roc_curves', None)
        sources[exp] = str(metric_path.relative_to(PROJECT)).replace('\\', '/')
        reports[exp], predictions[exp] = metric, rows
    assert all(reports[e]['classes'] == reports['C']['classes'] for e in reports)
    assert all([r['true'] for r in predictions[e]] == [r['true'] for r in predictions['A']] for e in ['B', 'C'])
    paired = {}
    for left, right in [('A', 'B'), ('A', 'C'), ('B', 'C')]:
        a = np.array([r['true'] == r['pred'] for r in predictions[left]])
        b = np.array([r['true'] == r['pred'] for r in predictions[right]])
        paired[f'{left}_{right}'] = dict(left=left, right=right, both_correct=int((a & b).sum()),
                                        both_wrong=int((~a & ~b).sum()),
                                        right_fixes_left=int((~a & b).sum()),
                                        right_regresses_left=int((a & ~b).sum()))
    classes = reports['C']['classes']
    def top5(row):
        indices = np.argsort(row['probabilities'])[-5:][::-1]
        return [dict(label=int(i), name=classes[i], score=row['probabilities'][i]) for i in indices]
    chosen = []
    rules = [('B sửa lỗi A', lambda i: predictions['A'][i]['pred'] != predictions['A'][i]['true'] and predictions['B'][i]['pred'] == predictions['B'][i]['true']),
             ('C đúng, B sai', lambda i: predictions['C'][i]['pred'] == predictions['C'][i]['true'] and predictions['B'][i]['pred'] != predictions['B'][i]['true']),
             ('C sai', lambda i: predictions['C'][i]['pred'] != predictions['C'][i]['true'])]
    for title, rule in rules:
        idx = next(i for i in range(10000) if i not in [v[1] for v in chosen] and rule(i))
        chosen.append((title, idx))
    images = DATA_DIR / 'presentation_demo'
    images.mkdir(exist_ok=True)
    dataset = CIFAR100(str(DATA_DIR), train=False, download=False)
    sample_ids = sorted(set(range(30)) | {i for _, i in chosen})
    samples = []
    for idx in sample_ids:
        image, label = dataset[idx]
        image.save(images / f'test_{idx}.png')
        samples.append(dict(id=idx, true=label, label=classes[label], image=f'../data/presentation_demo/test_{idx}.png',
                            predictions={e:dict(pred=predictions[e][idx]['pred'], top5=top5(predictions[e][idx])) for e in reports}))
    guard_memory()
    device = torch.device('cuda')
    state = read_checkpoint(output / 'runs' / protocol['checkpoints']['C']['run'] / 'best.pt')
    model = model_from_checkpoint(state, device)
    del state
    transform = evaluation_transform()
    masks = [('Gốc', None), ('Che giữa', (72, 72, 152, 152)),
             ('Che trái', (0, 72, 80, 152)), ('Che phải', (144, 72, 224, 152))]
    occlusion = []
    for title, idx in chosen:
        image, label = dataset[idx]
        variants = []
        for name, box in masks:
            edited = image.resize((224, 224), Image.Resampling.BILINEAR)
            if box:
                ImageDraw.Draw(edited).rectangle((box[0], box[1], box[2]-1, box[3]-1), fill=(128, 128, 128))
            with torch.inference_mode():
                scores = model(transform(edited).unsqueeze(0).to(device)).softmax(1)[0].cpu().tolist()
            if box is None:
                assert np.max(np.abs(np.array(scores)-np.array(predictions['C'][idx]['probabilities']))) < 5e-4
            filename = f'occlusion_{idx}_{len(variants)}.png'
            edited.save(images / filename)
            row = dict(probabilities=scores)
            variants.append(dict(name=name, box=box, image='../data/presentation_demo/'+filename,
                                 true_score=scores[label], predicted=classes[int(np.argmax(scores))], top5=top5(row)))
            guard_memory()
        occlusion.append(dict(id=idx, selection_rule=title, true=classes[label], variants=variants,
                              note='First matching test ID under stated rule; illustrative error analysis, not model selection.'))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    report = dict(protocol=protocol, sources=sources, metrics=reports, paired=paired,
                  evaluation_environment=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, batch_size=16, precision='FP32'),
                  samples=samples, occlusion=occlusion,
                  demo_scope='Original20 demo IDs0-19 plus10 fresh demo IDs20-29; all already evaluated in official test.',
                  fresh_demo_ids=list(range(20,30)),
                  masking='RGB128 rectangle80x80 before normalization on resized224 image; coordinates half-open.',
                  timing='Common FP32 evaluation, same local GPU and batch16; end-to-end includes loader/transfer/guard. Not forward-only latency.')
    save_json(output / 'final_report.json', report)
    print('Saved final_report.json; verified 30,000 predictions; generated local-only demo images and real ViT occlusion.')
