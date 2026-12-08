import math
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from catboost import CatBoostClassifier
from .data import NUMS, FEATURES, xmat


def ml_cv(records, yname='y', n_splits=5):
    X = xmat(records)
    y = np.asarray([r[yname] for r in records], dtype=int)
    groups = np.asarray([r['group'] for r in records])
    out = {model: np.full(len(y), np.nan, dtype=float) for model in ['logreg', 'catboost']}
    metrics = {model: [] for model in out}
    gkf = GroupKFold(n_splits=n_splits)
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups), start=1):
        if set(groups[tr]) & set(groups[te]):
            raise RuntimeError("Group leakage detected")
        ytr, yte = y[tr], y[te]
        ztr = [X[i] for i in tr]
        zte = [X[i] for i in te]
        prep = ColumnTransformer([('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), list(range(len(NUMS)))), ('cat', OneHotEncoder(handle_unknown='ignore'), list(range(len(NUMS), len(FEATURES))))])
        lr = Pipeline([('prep', prep), ('model', LogisticRegression(max_iter=600, random_state=42))])
        lr.fit(ztr, ytr)
        out['logreg'][te] = lr.predict_proba(zte)[:, 1]
        # Preserve the numeric missing-value sentinel from the original run.
        cX = lambda idx: [[str(X[i][j]) if j >= len(NUMS) else float(X[i][j]) if np.isfinite(X[i][j]) else -999.0 for j in range(len(FEATURES))] for i in idx]
        cat = CatBoostClassifier(iterations=350, depth=5, learning_rate=0.055, l2_leaf_reg=6, random_seed=42, loss_function='Logloss', verbose=False, thread_count=4, allow_writing_files=False)
        cat.fit(cX(tr), ytr, cat_features=list(range(len(NUMS), len(FEATURES))))
        out['catboost'][te] = cat.predict_proba(cX(te))[:, 1]
        for name in out:
            score = out[name][te]
            metric = {'fold': fold, 'train_n': len(tr), 'test_n': len(te), 'test_prevalence': round(float(yte.mean()), 4), 'roc_auc': round(float(roc_auc_score(yte, score)), 4), 'pr_auc': round(float(average_precision_score(yte, score)), 4), 'brier': round(float(brier_score_loss(yte, score)), 4)}
            top = int(math.ceil(0.2 * len(te)))
            best = np.argsort(score)[::-1][:top]
            metric['precision_at_20pct'] = round(float(yte[best].mean()), 4)
            metric['lift_at_20pct'] = round(float(yte[best].mean() / yte.mean()), 4)
            metrics[name].append(metric)
        print('FOLD', fold, [(name, metrics[name][-1]['roc_auc'], metrics[name][-1]['pr_auc']) for name in out], flush=True)
    if any(not np.isfinite(p).all() for p in out.values()):
        raise RuntimeError("Incomplete OOF predictions")
    return y, groups, out, metrics


def finalize_catboost(records, yname='y'):
    X = xmat(records)
    xdata = [[str(r[j]) if j >= len(NUMS) else float(r[j]) if np.isfinite(r[j]) else -999.0 for j in range(len(FEATURES))] for r in X]
    model = CatBoostClassifier(iterations=350, depth=5, learning_rate=0.055, l2_leaf_reg=6, random_seed=42, loss_function='Logloss', verbose=False, thread_count=4, allow_writing_files=False)
    model.fit(xdata, [r[yname] for r in records], cat_features=list(range(len(NUMS), len(FEATURES))))
    return dict(sorted(zip(FEATURES, [float(v) for v in model.get_feature_importance()]), key=lambda t: -t[1]))


def ranking_metrics(y, scores, fraction=0.2):
    y, scores = np.asarray(y), np.asarray(scores)
    if not 0 < fraction <= 1 or len(y) != len(scores) or not len(y):
        raise ValueError('Invalid ranking inputs or inspection budget.')
    k = max(1, int(len(y) * fraction))
    best = np.argsort(scores)[::-1][:k]
    return {'precision': float(y[best].mean()),
            'recall': float(y[best].sum() / y.sum()) if y.sum() else None,
            'lift': float(y[best].mean() / y.mean()) if y.mean() else None}


def summarize_models(y, oof, folds):
    result = {}
    for name, scores in oof.items():
        rank = ranking_metrics(y, scores)
        result[name] = {
            'pooled_oof_roc_auc': float(roc_auc_score(y, scores)),
            'pooled_oof_average_precision': float(average_precision_score(y, scores)),
            'oof_brier': float(brier_score_loss(y, scores)),
            'pooled_precision_at_top_20pct': rank['precision'],
            'pooled_recall_at_top_20pct': rank['recall'],
            'pooled_lift_top_20pct': rank['lift'],
            'folds': folds[name],
        }
    return result
