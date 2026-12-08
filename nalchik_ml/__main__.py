import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import numpy as np
from .data import SHEET, audit, build_features, read_workbook
from .modeling import ml_cv, finalize_catboost, summarize_models
from .reporting import make_charts, plot_moran, plot_budget


def main():
    parser = argparse.ArgumentParser(description='Run the facade classification experiment locally.')
    parser.add_argument('--input', type=Path, required=True, help='Path to private XLSX')
    parser.add_argument('--sheet', default=SHEET)
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_workbook(args.input, args.sheet)
    summary = {'source_sheet': args.sheet, **audit(rows)}
    records = build_features(rows)
    summary.update(ml_cells_after_excluding_staircases=len(records),
                   ml_positive_count=sum(r['y'] for r in records),
                   ml_positive_rate=float(np.mean([r['y'] for r in records])),
                   room_positive_rate=float(np.mean([r['y_room'] for r in records])))
    print(f'Loaded {len(rows):,} survey cells; {len(records):,} ML observations.', flush=True)
    y, groups, oof, folds = ml_cv(records)
    importance = finalize_catboost(records)
    pairs = make_charts(rows, records, y, oof, importance, args.output)
    summary['by_side_rates'] = {side: dict(any_extension_rate_excl_staircases=p[0],
                                  commercial_ground_floor_rate=p[1], eligible_n=p[2], ground_n=p[3])
                                 for side, p in zip(['лицо', 'спина', 'бок1', 'бок2'], pairs)}
    summary['ml_metrics'] = summarize_models(y, oof, folds)
    summary['feature_importance_exploratory'] = importance
    summary['environment'] = {'python': sys.version.split()[0], **{name: importlib.metadata.version(name)
                              for name in ['numpy', 'scikit-learn', 'catboost', 'matplotlib']}}
    plot_moran(Path(__file__).resolve().parents[1] / 'research' / 'reported_spatial_metrics.csv', args.output)
    plot_budget(y, oof, args.output)
    (args.output / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Saved aggregate metrics and figures.', flush=True)


if __name__ == '__main__':
    main()
