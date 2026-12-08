import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import average_precision_score
from .data import FIELDS, boolean, tofloat
from .modeling import ranking_metrics

COLOR = '#276EF1'
ACC = '#D65C63'
MID = '#E8EDF4'


def set_style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 180, 'axes.titlesize': 15, 'axes.titleweight': 'bold', 'axes.labelcolor': '#233141', 'text.color': '#122031', 'axes.edgecolor': '#CCD3DA', 'xtick.color': '#445466', 'ytick.color': '#445466'})


def save(fig, filename, out_dir):
    fig.savefig(out_dir / filename, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_charts(rows, records, y, oo, importance, out_dir):
    set_style()
    labels = ['Новый балкон', 'Расширенный балкон', 'Новая комната', 'Расширенная комната']
    nums = [sum((boolean(r.get(t)) for r in rows)) for t in ['Бал', 'Бал+', 'Ком', 'Ком+']]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    bars = ax.barh(labels[::-1], nums[::-1], color=[ACC, ACC, COLOR, COLOR][::-1], height=0.62)
    for b, v in zip(bars, nums[::-1]):
        ax.text(v + 22, b.get_y() + b.get_height() / 2, f'{v:,}'.replace(',', ' '), va='center', fontsize=11)
    ax.set_xlim(0, max(nums) * 1.22)
    ax.set_xlabel('Число записей типа пристройки')
    ax.set_title('В Искоже преобладают балконные изменения', loc='left', pad=18)
    ax.grid(axis='x', alpha=0.13)
    ax.set_axisbelow(True)
    fig.text(0.1, 0.0, f'{sum(nums):,} отметок типов; одна ячейка может иметь несколько типов.', fontsize=9, color='#627083')
    save(fig, '01_forms.png', out_dir)
    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    floors = sorted(set((int(r['floor']) for r in records if np.isfinite(r['floor']) and r['floor'] >= 1 and (r['floor'] <= 10))))
    floors = [f for f in floors if f <= 5 and sum((int(r['floor']) == f for r in records)) >= 40]
    ct = [sum((int(r['floor']) == floor and r['y'] == 1 for r in records)) for floor in floors]
    cb = [sum((int(r['floor']) == floor for r in records)) for floor in floors]
    rb = [sum((int(r['floor']) == floor and r['y_room'] == 1 for r in records)) for floor in floors]
    ax.plot(floors, np.array(ct) / np.array(cb), label='Любая объёмная пристройка', color=COLOR, lw=2.3, marker='o')
    ax.plot(floors, np.array(rb) / np.array(cb), label='Комнатная пристройка', color=ACC, lw=2.3, marker='o')
    ax.set_xticks(floors)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('Этаж')
    ax.set_ylabel('Доля ячеек с пристройкой')
    ax.set_title('Комнатные пристройки особенно часты на первом этаже', loc='left', pad=16)
    ax.grid(alpha=0.15)
    ax.legend(loc='upper right', frameon=False)
    fig.text(0.12, -0.01, 'Показаны этажи 1–5 для сопоставимости; более высокие дома имеют другую структуру выборки.', fontsize=9, color='#627083')
    save(fig, '02_floors.png', out_dir)
    selected = ['лицо', 'спина', 'бок1', 'бок2']
    pairs = []
    for side in selected:
        arr = [r for r in rows if r.get('Сторона') == side and (not boolean(r.get('ЛК')))]
        residential = sum((any((boolean(r.get(t)) for t in FIELDS)) for r in arr)) / len(arr)
        ground = [r for r in arr if tofloat(r['Этаж']) == 1.0]
        commercial = sum((boolean(r.get('К')) for r in ground)) / len(ground) if ground else float('nan')
        pairs.append((residential, commercial, len(arr), len(ground)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True)
    x = np.arange(len(selected))
    for ax, i, color, ttl in [(ax1, 0, COLOR, 'Объёмные изменения: все этажи'), (ax2, 1, ACC, 'Коммерция: только 1-й этаж')]:
        vals = [p[i] for p in pairs]
        bars = ax.bar(x, vals, color=color, width=0.58)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f'{v:.1%}', ha='center', fontsize=10)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(x, selected)
        ax.set_title(ttl, fontsize=12, weight='bold', pad=15)
        ax.grid(axis='y', alpha=0.12)
        ax.set_axisbelow(True)
    fig.suptitle('Форма и функция по-разному связаны со стороной фасада', fontweight='bold', fontsize=15, y=1.04)
    fig.text(0.09, -0.03, 'Полевые коды «лицо» и «спина» не тождественны проверенным улица/двор. Коммерция — видимый функциональный код.', fontsize=8.5, color='#627083')
    save(fig, '03_facades.png', out_dir)
    keys = list(importance)[:7]
    values = [importance[k] for k in keys]
    transl = {'floor': 'Этаж', 'height': 'Этажность дома', 'year': 'Год постройки', 'apartments': 'Число квартир', 'relative_floor': 'Относительный этаж', 'h_position': 'Положение между краями', 'row_index': 'Номер ряда', 'side': 'Сторона фасада', 'material': 'Материал / тип'}
    fig, ax = plt.subplots(figsize=(9, 5))
    b = ax.barh([transl[t] for t in keys[::-1]], values[::-1], color=COLOR, height=0.65)
    for r, v in zip(b, values[::-1]):
        ax.text(v + 0.15, r.get_y() + r.get_height() / 2, f'{v:.1f}', va='center')
    ax.set_xlim(0, max(values) * 1.19)
    ax.set_xlabel('CatBoost: feature importance (относительная оценка)')
    ax.set_title('Какие признаки использовала модель', loc='left', pad=18)
    ax.grid(axis='x', alpha=0.12)
    ax.set_axisbelow(True)
    fig.text(0.12, -0.01, 'Важность ≠ причинный эффект. Модель обучена на всех данных только для диагностики.', fontsize=9, color='#627083')
    save(fig, '04_features.png', out_dir)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    values = [average_precision_score(y, oo[n]) for n in ('logreg', 'catboost')]
    names = ['Logistic Regression', 'CatBoost']
    ax1.bar(names, values, color=[MID, COLOR], width=0.54)
    ax1.axhline(y.mean(), color=ACC, ls='--', linewidth=2, label=f'База: {y.mean():.1%}')
    for i, v in enumerate(values):
        ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')
    ax1.set_ylim(0, max(values + [y.mean()]) * 1.34)
    ax1.set_ylabel('Average Precision (вне обучающих домов)')
    ax1.set_title('Обобщение на новые адреса', loc='left', pad=16)
    ax1.legend(frameon=False)
    ax1.grid(axis='y', alpha=0.12)
    ax1.set_axisbelow(True)
    percentages = [5, 10, 20, 30, 40, 50, 70, 100]
    for name, col in [('logreg', '#A2ADBC'), ('catboost', COLOR)]:
        scores = oo[name]
        idx = np.argsort(scores)[::-1]
        precisions = [y[idx[:max(1, int(len(idx) * v / 100))]].mean() for v in percentages]
        ax2.plot(percentages, precisions, marker='o', label=name, linewidth=2, color=col)
    ax2.axhline(y.mean(), color=ACC, ls='--', linewidth=1.5)
    ax2.set_xticks(percentages)
    ax2.set_xlabel('Доля ячеек, направленных на осмотр (%)')
    ax2.set_ylabel('Precision в верхнем рейтинге')
    ax2.yaxis.set_major_formatter(PercentFormatter(1))
    ax2.set_title('Ранжирование для полевой проверки', loc='left', pad=16)
    ax2.grid(alpha=0.14)
    ax2.legend(frameon=False)
    fig.suptitle('ML — способ приоритизации обследования, не проверка законности', y=1.05, fontsize=14, fontweight='bold')
    save(fig, '05_model.png', out_dir)
    return pairs


def plot_moran(source, out_dir):
    import csv
    with source.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    set_style()
    fig, ax = plt.subplots(figsize=(8, 4.3))
    values = [float(row['morans_i_mean']) for row in rows]
    bars = ax.bar([row['type'] for row in rows], values, color=['#9BA6B5', '#9BA6B5', COLOR, COLOR], width=.63)
    ax.bar_label(bars, fmt='%.3f', padding=4)
    ax.set_ylim(0, .35)
    ax.set_ylabel("Mean Moran's I")
    ax.set_title('Room extensions exhibit stronger spatial autocorrelation', fontsize=13)
    ax.grid(axis='y', alpha=.18)
    fig.text(.12, -.01, 'Reported research results; not recomputed on the ML sample.', fontsize=9)
    save(fig, '06_moran.png', out_dir)


def plot_budget(y, oof, out_dir):
    set_style()
    values = [float(y.mean()), ranking_metrics(y, oof['logreg'])['precision'], ranking_metrics(y, oof['catboost'])['precision']]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bars = ax.bar(['Random selection', 'Logistic regression', 'CatBoost'], values, color=['#9BA6B5', '#9BA6B5', COLOR], width=.6)
    ax.bar_label(bars, labels=[f'{v:.1%}' for v in values], padding=4)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, max(values)*1.25)
    ax.set_ylabel('Precision@20%')
    ax.set_title('Inspection yield with a fixed 20% budget')
    ax.grid(axis='y', alpha=.15)
    fig.text(.12, -.01, 'Offline evaluation on pooled out-of-fold predictions.', fontsize=9)
    save(fig, '07_precision_at_20.png', out_dir)
