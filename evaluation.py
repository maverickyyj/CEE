import numpy as np
from sklearn.metrics import roc_auc_score


def ranking_metrics(scores, positive):
    # Preserve the original ascending argsort and reverse its order for tied scores.
    order = np.argsort(scores, axis=1)[:, ::-1]
    ranked = np.take_along_axis(positive, order, axis=1)
    hits = ranked.cumsum(axis=1)
    ranks = np.arange(1, scores.shape[1] + 1)
    counts = positive.sum(axis=1)
    precision = ((hits / ranks) * ranked).sum(axis=1) / np.maximum(counts, 1)
    coverage = ((ranked * ranks).max(axis=1).mean() - 1) / scores.shape[1]

    # Ranking loss counts ties between a positive and a negative as errors.
    errors = 0.0
    for row, mask in zip(scores, positive):
        if mask.any() and not mask.all():
            errors += (row[~mask, None] >= row[mask]).mean()
    return precision.mean(), 1 - errors / len(scores), 1 - coverage, hits


def top_k_auc(hits):
    # The reported AUC integrates the ROC points for k = 1, ..., number of labels.
    tp = hits.sum(axis=0)
    fp = hits.shape[0] * np.arange(1, hits.shape[1] + 1) - tp
    tpr = tp / tp[-1]
    fpr = fp / fp[-1]
    area = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5)
    return area / (fpr[-1] - fpr[0])


def do_metric(y_prob, label):
    positive = label > 0.5
    predicted = y_prob > 0.5
    ap, rank_score, coverage_score, hits = ranking_metrics(y_prob, positive)
    hamming_score = (predicted == positive).mean()
    one_error_score = positive[np.arange(len(label)), y_prob.argmax(axis=1)].mean()
    valid = positive.any(axis=0) & ~positive.all(axis=0)
    macro_auc = np.mean([roc_auc_score(label[:, i], y_prob[:, i]) for i in np.flatnonzero(valid)])

    true_positive = (predicted & positive).sum(axis=0)
    denominator = predicted.sum(axis=0) + positive.sum(axis=0)
    macro_f1 = (2 * true_positive / np.maximum(denominator, 1)).mean()
    micro_f1 = 2 * true_positive.sum() / max(denominator.sum(), 1)
    return np.array([
        ap, hamming_score, rank_score, top_k_auc(hits), one_error_score,
        coverage_score, macro_auc, macro_f1, micro_f1,
    ])
