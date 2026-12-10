import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def weighted_f1(labels, scores, f1_mode='oracle'):
    if f1_mode == 'threshold':
        return float(f1_score(labels, scores >= 0.5, average='weighted', zero_division=0))
    if f1_mode != 'oracle':
        raise ValueError(f'Unsupported F1 mode: {f1_mode}')
    prediction = np.zeros_like(labels)
    ranking = np.argsort(-scores, axis=1)
    for target, order, output in zip(labels, ranking, prediction):
        k = int(target.sum())
        if k > 0:
            output[order[:k]] = 1
    return float(f1_score(labels, prediction, average='weighted', zero_division=0))


def evaluate(labels, scores, frequency, f1_mode='oracle'):
    positive = labels.sum(1)
    valid = positive > 0
    labels_eval = labels[valid]
    scores_eval = scores[valid]
    positive_eval = positive[valid]

    ranking = np.argsort(-scores_eval, axis=1)
    hits10 = np.take_along_axis(labels_eval, ranking[:, :10], axis=1).sum(1)
    hits20 = np.take_along_axis(labels_eval, ranking[:, :20], axis=1).sum(1)

    result = {
        'W-F1': weighted_f1(labels_eval, scores_eval, f1_mode),
        'Recall@10': float((hits10 / positive_eval).mean()),
        'Recall@20': float((hits20 / positive_eval).mean()),
        'Micro-AUPRC': float(average_precision_score(labels_eval.ravel(), scores_eval.ravel())),
    }
    observed = labels_eval.sum(0) > 0
    result['Macro-AUPRC'] = (
        float(average_precision_score(labels_eval[:, observed], scores_eval[:, observed], average='macro'))
        if observed.any() else 0.0
    )
    for name, mask in [
        ('LE5-F1', frequency <= 5),
        ('Mid-F1', (frequency >= 6) & (frequency <= 20)),
        ('High-F1', frequency > 20),
    ]:
        if mask.any():
            if f1_mode == 'threshold':
                result[name] = float(f1_score(labels_eval[:, mask], scores_eval[:, mask] >= 0.5, average='micro', zero_division=0))
            else:
                result[name] = weighted_f1(labels_eval[:, mask], scores_eval[:, mask])
        else:
            result[name] = 0.0
    return result
