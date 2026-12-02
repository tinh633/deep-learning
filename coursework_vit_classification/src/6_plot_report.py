"""What: Xuất ảnh biểu đồ và ma trận cho báo cáo test A/B/C/D.
Why: PNG có nhãn/trục, dùng độc lập trong slide và đối chiếu HTML.
Which: final_report.json, history.json, NumPy và Matplotlib Agg.
When: Sau 5_report.py, không inference hoặc đọc pixel dataset.
Where: outputs/report_figures/*.png và manifest.json.
How: Confusion100 lớp,12 lớp khó, metric, chi phí và đường học thật.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import PROJECT


if __name__ == '__main__':
    report = json.loads((PROJECT / 'outputs/final_report.json').read_text(encoding='utf-8'))
    output = PROJECT / 'outputs/report_figures'
    output.mkdir(exist_ok=True)
    # D: test sau khóa protocol, chạy CPU FP32; lấy từ gói bàn giao, không sửa final_report.json (A/B/C khóa).
    d_path = PROJECT.parent / 'D_ban_giao/training/lan_18/evaluation/test_best_1/metrics.json'
    report['metrics']['D'] = json.loads(d_path.read_text(encoding='utf-8'))
    report['protocol']['checkpoints']['D'] = {'run': 'lan_18'}
    EXPS = ['A', 'B', 'C', 'D']
    colors = ['#7e9c32', '#347eb5', '#c37860', '#8a5fd0']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    files = []
    def save(fig, name):
        fig.savefig(output / name, dpi=160, bbox_inches='tight')
        plt.close(fig)
        files.append(name)
    for exp, metric in report['metrics'].items():
        matrix = np.asarray(metric['confusion_matrix'])
        labels = metric['classes']
        fig, ax = plt.subplots(figsize=(17, 15))
        image = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=100, interpolation='nearest')
        ax.set_xticks(range(100), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(100), labels, fontsize=6)
        ax.set_xlabel('Predicted class', fontsize=13)
        ax.set_ylabel('True class', fontsize=13)
        ax.set_title(f'{exp}: {metric["model"]} | official test n=10,000{' | post-lock, CPU' if exp == 'D' else ''} | accuracy={metric["accuracy"]:.2%}', pad=18)
        fig.colorbar(image, ax=ax, fraction=.03, pad=.02, label='Image count (100 true examples per class)')
        save(fig, f'confusion_{exp}.png')
        indices = np.argsort(np.diag(matrix), kind='stable')[:12]
        sub = matrix[np.ix_(indices, indices)]
        fig, ax = plt.subplots(figsize=(11, 10))
        image = ax.imshow(sub, cmap='Blues', vmin=0, vmax=100, interpolation='nearest')
        ax.set_xticks(range(12), [labels[i] for i in indices], rotation=45, ha='right')
        ax.set_yticks(range(12), [labels[i] for i in indices])
        ax.set_xlabel('Predicted class (selected subset)')
        ax.set_ylabel('True class (selected subset)')
        ax.set_title(f'{exp}: 12 lowest-recall classes\nSubset only: each displayed row need not sum to 100', pad=16)
        for i in range(12):
            for j in range(12):
                ax.text(j, i, str(sub[i, j]), ha='center', va='center', color='white' if sub[i, j]>50 else '#153147', fontsize=10)
        fig.colorbar(image, ax=ax, fraction=.04, pad=.03, label='Image count')
        save(fig, f'confusion_hard_{exp}.png')
    specifications = [('Top-1 accuracy', 'accuracy', True), ('Top-5 accuracy', 'top5_accuracy', True),
                      ('Macro F1', 'macro_f1', True), ('Macro AP (OvR)', 'macro_ap', True),
                      ('Macro ROC-AUC (OvR)', 'macro_auc', True), ('Cross-entropy loss (lower is better)', 'loss', False)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (label, key, percent) in zip(axes.flat, specifications):
        values = [report['metrics'][e][key] * (100 if percent else 1) for e in EXPS]
        ax.bar(EXPS, values, color=colors, width=.55)
        ax.set_ylim(0, 100 if percent else max(1, max(values)*1.2))
        ax.set_ylabel('%' if percent else 'Loss')
        ax.set_title(label)
        ax.grid(axis='y', alpha=.16)
        ax.set_axisbelow(True)
        for x, v in enumerate(values):
            ax.text(x, v+(1 if percent else .015), f'{v:.2f}' if percent else f'{v:.4f}', ha='center', fontsize=10)
    fig.suptitle('CIFAR-100 official test | A/B/C locked, D post-lock (CPU) | n=10,000 each', fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, .95])
    save(fig, 'metric_comparison.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, title, unit in [(axes[0], 'evaluation_seconds', 'End-to-end evaluation time', 'Seconds'),
                                 (axes[1], 'peak_allocated_mib', 'Peak CUDA tensor allocation', 'MiB')]:
        names = [e for e in EXPS if report['metrics'][e].get(key) is not None]
        values = [report['metrics'][e][key] for e in names]
        ax.bar(names, values, color=colors[:len(names)], width=.55)
        ax.set_ylim(0, max(values)*1.2)
        ax.set_title(title)
        ax.set_ylabel(unit)
        for x, v in enumerate(values):
            ax.text(x, v+max(values)*.02, f'{v:.1f}', ha='center')
    fig.suptitle('A/B/C: same local GPU. D: CPU, post-lock (time not comparable; no CUDA memory) | FP32, batch16')
    fig.tight_layout(rect=[0, 0, 1, .93])
    save(fig, 'evaluation_cost.png')
    fig, axes = plt.subplots(4, 2, figsize=(13, 14))
    for row, exp in enumerate(EXPS):
        run = report['protocol']['checkpoints'][exp]['run']
        history = json.loads((PROJECT / 'outputs/runs' / run / 'history.json').read_text(encoding='utf-8'))
        for col, (key, title) in enumerate([('accuracy', 'Accuracy (%)'), ('loss', 'Cross-entropy loss')]):
            ax = axes[row, col]
            for kind, color in [('train', '#729331'), ('val', '#347eb5')]:
                ax.plot([r['epoch'] for r in history], [r[kind+'_'+key]*(100 if key=='accuracy' else 1) for r in history],
                        label='Online train' if kind=='train' else 'Validation', color=color, marker='.', markersize=4)
            ax.set_title(f'{exp} / {run}: {title}')
            ax.set_xlabel('Epoch')
            ax.grid(alpha=.2)
            ax.legend(fontsize=9)
    fig.suptitle('Final training histories | train uses augmentation, validation is fixed eval', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, .97])
    save(fig, 'learning_curves.png')
    (output / 'manifest.json').write_text(json.dumps({'source':'outputs/final_report.json + D_ban_giao/training/lan_18/evaluation/test_best_1/metrics.json (D, post-lock)', 'files':files,
        'scope':'Numeric plots only; no dataset pixels; matrix rows=true, columns=predicted; full test support100/class.'},indent=2)+'\n',encoding='utf-8')
    print('Saved',len(files),'PNG figures in',output)
