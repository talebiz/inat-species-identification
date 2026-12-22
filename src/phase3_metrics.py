"""Evaluation tables, paired geographic bootstrap, and benchmark figures."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


MODEL_NAMES = {
    'majority': 'Majority', 'metadata_logistic': 'Metadata LR',
    'image_logistic': 'Image LR', 'image_knn': 'Image k-NN',
    'fusion_logistic': 'Fusion LR',
}
IMAGE = 'image_logistic'
FUSION = 'fusion_logistic'


def reliability(confidence, correct, mask, n_bins):
    bin_id = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    rows = []
    for i in range(n_bins):
        take = mask & (bin_id == i)
        if take.any():
            rows.append({
                'lower': i / n_bins, 'upper': (i + 1) / n_bins, 'n': int(take.sum()),
                'mean_confidence': float(confidence[take].mean()), 'accuracy': float(correct[take].mean()),
            })
    return rows


def block_bootstrap(test, predictions, classes, config):
    blocks = test.block.unique()
    rng = np.random.default_rng(config['seed'])
    draws = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)),
                            size=config['bootstrap_replicates'])
    y = test.species_id.to_numpy()
    within_block = [test.block.eq(block).to_numpy() for block in blocks]
    keep = (draws @ np.stack([np.bincount(np.searchsorted(classes, y[mask]), minlength=len(classes))
                              for mask in within_block]) > 0).all(axis=1)
    draws = draws[keep]
    if not len(draws):
        raise ValueError('No geographic bootstrap draw contains all training classes.')
    scores = {}
    for name, pred in predictions.items():
        counts = np.stack([confusion_matrix(y[mask], pred[mask], labels=classes)
                           for mask in within_block])
        resampled = (draws @ counts.reshape(len(blocks), -1)).reshape(-1, len(classes), len(classes))
        f1 = 2 * np.diagonal(resampled, axis1=1, axis2=2) / (resampled.sum(1) + resampled.sum(2))
        scores[name] = f1.mean(axis=1)
    comparisons = dict(scores)
    for other in (IMAGE, 'metadata_logistic', 'image_knn'):
        comparisons[f'{FUSION} - {other}'] = scores[FUSION] - scores[other]
    rows = []
    for contrast, values in comparisons.items():
        lo, hi = np.quantile(values, [0.025, 0.975])
        rows.append(dict(contrast=contrast, lower_95=lo, upper_95=hi, n_blocks=len(blocks),
                         valid_draws=len(draws), requested_draws=len(keep)))
    return pd.DataFrame(rows)


def error_examples(predictions, frequency, limit):
    image = predictions[IMAGE]
    fusion = predictions[FUSION]
    comparable = fusion[['observation_uuid', 'representative_photo_id', 'species_id',
                         'predicted_species_id', 'confidence']].rename(columns={
                             'predicted_species_id': 'fusion_prediction', 'confidence': 'fusion_confidence',
                         }).assign(image_prediction=image.predicted_species_id.to_numpy(),
                                   image_confidence=image.confidence.to_numpy())
    image_correct = comparable.image_prediction.eq(comparable.species_id)
    fusion_correct = comparable.fusion_prediction.eq(comparable.species_id)
    rare = comparable.species_id.map(frequency).eq('rare')
    selections = [
        ('rare_fusion_error', rare & ~fusion_correct, 'fusion_confidence'),
        ('fusion_corrects_image', ~image_correct & fusion_correct, 'fusion_confidence'),
        ('fusion_breaks_image', image_correct & ~fusion_correct, 'fusion_confidence'),
    ]
    return pd.concat([
        comparable.loc[mask].sort_values([confidence, 'observation_uuid'], ascending=[False, True])
        .head(limit).assign(error_type=case, category_total=int(mask.sum()))
        for case, mask, confidence in selections
    ], ignore_index=True)


def benchmark(frame, species, probabilities, config):
    classes = species.index.to_numpy()
    rare = species.frequency_group.eq('rare').to_numpy()
    rows, class_rows, calibration, bins, confusion = [], [], [], [], []
    test_predictions = {}
    probability_tables = []
    for split, models in probabilities.items():
        part = frame.loc[frame.split.eq(split)].reset_index(drop=True)
        y = part.species_id.to_numpy()
        y_encoded = np.searchsorted(classes, y)
        for name, proba in models.items():
            chosen = proba.argmax(axis=1)
            pred = classes[chosen]
            confidence = proba.max(axis=1)
            correct = pred == y
            precision, recall, f1, support = precision_recall_fscore_support(
                y, pred, labels=classes, zero_division=0,
            )
            predicted = part[['observation_uuid', 'representative_photo_id', 'species_id']].assign(
                split=split, model=name, predicted_species_id=pred, confidence=confidence,
            )
            probability_tables.append(predicted.join(pd.DataFrame(proba, columns=[f'p_{c}' for c in classes])))
            row = dict(split=split, model=name, n=len(y), accuracy=correct.mean(),
                       balanced_accuracy=recall.mean(), macro_precision=precision.mean(),
                       macro_f1=f1.mean(), rare_macro_f1=f1[rare].mean(), frequent_macro_f1=f1[~rare].mean(),
                       log_loss=-np.log(proba[np.arange(len(y)), y_encoded].clip(min=np.finfo(float).eps)).mean(),
                       brier_multiclass=np.square(proba - np.eye(len(classes))[y_encoded]).sum(axis=1).mean())
            overall = np.ones(len(y), dtype=bool)
            for cohort, mask in [('all', overall), ('true_rare', rare[y_encoded]),
                                 ('predicted_rare', rare[chosen])]:
                binned = reliability(confidence, correct, mask, config['calibration_bins'])
                count = int(mask.sum())
                ece = sum(b['n'] * abs(b['mean_confidence'] - b['accuracy']) for b in binned) / count if count else np.nan
                wrong = mask & ~correct
                if cohort == 'all':
                    row['ece'] = ece
                if split == 'test':
                    bins.extend(dict(model=name, cohort=cohort, **b) for b in binned)
                    calibration.append(dict(
                        model=name, cohort=cohort, n=count, n_errors=int(wrong.sum()), ece=ece,
                        mean_confidence=confidence[mask].mean() if count else np.nan,
                        accuracy=correct[mask].mean() if count else np.nan,
                        mean_error_confidence=confidence[wrong].mean() if wrong.any() else np.nan,
                    ))
            rows.append(row)
            if split != 'test':
                continue
            test_predictions[name] = predicted
            class_rows.append(species.reset_index().assign(model=name, test_support=support,
                              precision=precision, recall=recall, f1=f1))
            counts = confusion_matrix(y, pred, labels=classes)
            confusion.extend(dict(model=name, true_species_id=actual, predicted_species_id=guess,
                                  count=int(counts[i, j]))
                             for i, actual in enumerate(classes) for j, guess in enumerate(classes))

    scores = pd.DataFrame(rows)
    test = frame.loc[frame.split.eq('test')]
    test_scores = scores.loc[scores.split.eq('test')].set_index('model')
    intervals = block_bootstrap(test, {name: table.predicted_species_id.to_numpy()
                                     for name, table in test_predictions.items()}, classes, config)
    point = test_scores.macro_f1.to_dict()
    for contrast in intervals.contrast:
        if ' - ' in contrast:
            left, right = contrast.split(' - ')
            point[contrast] = point[left] - point[right]
    intervals.insert(1, 'point_macro_f1', intervals.contrast.map(point))
    summary = {
        'primary_metric': 'macro_f1',
        'primary_contrast': f'{FUSION} - {IMAGE}',
        'primary_result': intervals.loc[intervals.contrast.eq(f'{FUSION} - {IMAGE}')].iloc[0].to_dict(),
        'split_selection': 'train fits; validation selects by macro-F1; final test after selection without refit',
        'largest_test_observer_n': int(test.observer_id.value_counts().max()),
        'calibration_bins': config['calibration_bins'],
    }
    return {
        'benchmark': scores, 'test_per_class': pd.concat(class_rows, ignore_index=True),
        'predictions': pd.concat(probability_tables, ignore_index=True),
        'test_confusion': pd.DataFrame(confusion), 'test_bootstrap': intervals,
        'test_calibration': pd.DataFrame(calibration), 'test_reliability_bins': pd.DataFrame(bins),
        'test_error_examples': error_examples(test_predictions, species.frequency_group, config['examples_per_error_type']),
    }, summary


def plot_results(tables, species, figure_dir):
    confusion = tables['test_confusion']
    labels = [f'{name[0]}. {name.split(maxsplit=1)[1]}' for name in species.species_name]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
    for axis, name in zip(axes, (IMAGE, FUSION)):
        rows = confusion.loc[confusion.model.eq(name)]
        counts = rows.pivot(index='true_species_id', columns='predicted_species_id', values='count')
        counts = counts.reindex(index=species.index, columns=species.index).to_numpy()
        rates = counts / counts.sum(axis=1, keepdims=True)
        heat = axis.imshow(rates, vmin=0, vmax=1, cmap='Blues')
        for i, j in zip(*np.nonzero(counts)):
            axis.text(j, i, counts[i, j], ha='center', va='center', fontsize=8,
                      color='white' if rates[i, j] > 0.55 else '#16283c')
        axis.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
                 yticklabels=labels, title=MODEL_NAMES[name], xlabel='Predicted species')
        axis.tick_params(axis='x', labelrotation=55, labelsize=8)
        axis.tick_params(axis='y', labelsize=8)
    axes[0].set_ylabel('True species')
    fig.colorbar(heat, ax=axes, shrink=0.65, label='Fraction of true class')
    fig.savefig(figure_dir / 'test_confusion.png', dpi=170)
    plt.close(fig)

    bins = tables['test_reliability_bins']
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.16, top=0.86, wspace=0.14)
    for axis, (cohort, title) in zip(axes, [('all', 'All test observations'),
                                         ('true_rare', 'True rare species'), ('predicted_rare', 'Predicted rare species')]):
        axis.plot([0, 1], [0, 1], color='0.5', linestyle='--', linewidth=1)
        for name, color in [(IMAGE, '#287498'), (FUSION, '#ae501b')]:
            group = bins.loc[bins.cohort.eq(cohort) & bins.model.eq(name)]
            axis.scatter(group.mean_confidence, group.accuracy, s=12 + 3 * group.n,
                         color=color, alpha=0.75, label=MODEL_NAMES[name])
        axis.set(xlim=(0, 1.02), ylim=(0, 1.02), title=title, xlabel='Mean confidence')
        axis.grid(alpha=0.16)
    axes[0].set_ylabel('Observed accuracy')
    axes[-1].legend(loc='upper left', fontsize=8, markerscale=0.65)
    fig.savefig(figure_dir / 'test_reliability.png', dpi=170)
    plt.close(fig)
