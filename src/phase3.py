"""Fit and benchmark species classifiers on the fixed observation split."""

import hashlib
import importlib.metadata
import json
import platform
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .config import ROOT
from .phase3_metrics import benchmark, plot_results


OUT = ROOT / 'reports/phase3'
FIG = ROOT / 'figures/phase3'
MODELS = ROOT / 'models/phase3'
CONFIG = ROOT / 'configs/phase3_config.yaml'
METADATA = ['latitude', 'longitude', 'month_sin', 'month_cos']
IMAGE_DIM = 512
SPLITS = ('train', 'validation', 'test')
INPUTS = {
    'split': ROOT / 'data/processed/phase1/provisional_split.parquet',
    'observations': ROOT / 'data/processed/phase2/observations.parquet',
    'embeddings': ROOT / 'data/processed/phase2/observation_embeddings.npz',
    'photos': ROOT / 'data/processed/phase2/photo_manifest.parquet',
    'embedding_model': ROOT / 'reports/phase2/embedding_model.json',
}


def load_data():
    observations = pd.read_parquet(INPUTS['observations'], columns=[
        'observation_uuid', 'split', 'species_id', 'species_name', 'observer_id',
        'duplicate_excluded', 'analysis_eligible', 'representative_photo_id', *METADATA,
    ])
    original = pd.read_parquet(INPUTS['split']).set_index('observation_uuid')
    if not original.index.is_unique:
        raise ValueError('The fixed split must contain one row per observation.')
    if not observations.observation_uuid.is_unique:
        raise ValueError('Phase 2 must contain one row per observation.')
    fixed = original.reindex(observations.observation_uuid)
    if not np.array_equal(fixed.split.to_numpy(), observations.split.to_numpy()):
        raise ValueError('A phase-two observation changed its original split.')
    eligibility = observations.split.isin(SPLITS) & ~observations.duplicate_excluded
    if not eligibility.equals(observations.analysis_eligible):
        raise ValueError('Phase-two eligibility disagrees with the split and duplicate flags.')
    with np.load(INPUTS['embeddings'], allow_pickle=False) as archive:
        if not np.array_equal(archive['observation_uuid'], observations.observation_uuid.to_numpy(dtype=str)):
            raise ValueError('Fixed embeddings do not align with the phase-two observations.')
        image = archive['embeddings']
    if image.shape != (len(observations), IMAGE_DIM) or not np.isfinite(image).all():
        raise ValueError('Invalid fixed image vectors.')
    if not np.allclose(np.linalg.norm(image, axis=1), 1, atol=1e-5):
        raise ValueError('Expected L2-normalized observation embeddings.')

    observations['block'] = fixed.block.to_numpy()
    frame = observations.loc[eligibility].reset_index(drop=True)
    train_classes = np.unique(frame.loc[frame.split.eq('train'), 'species_id'])
    coverage = []
    for split in SPLITS:
        part = frame.loc[frame.split.eq(split)]
        if not np.array_equal(np.unique(part.species_id), train_classes):
            raise ValueError(f'Class coverage changed in {split}.')
        coverage.append({
            'split': split, 'phase1': int(original.split.eq(split).sum()),
            'decoded': int(observations.split.eq(split).sum()), 'eligible': len(part),
            'observers': part.observer_id.nunique(), 'blocks': part.block.nunique(),
            'min_per_class': int(part.groupby('species_id').size().min()),
        })
    for left, right in combinations(SPLITS, 2):
        if set(frame.loc[frame.split.eq(left), 'observer_id']) & set(frame.loc[frame.split.eq(right), 'observer_id']):
            raise ValueError(f'Observer overlap between {left} and {right}.')
    if set(frame.loc[frame.split.eq('test'), 'block']) & set(frame.loc[frame.split.ne('test'), 'block']):
        raise ValueError('A test block occurs in model development.')
    photos = pd.read_parquet(INPUTS['photos'], columns=['observation_uuid', 'photo_id', 'duplicate_group'])
    retained = photos.loc[photos.observation_uuid.isin(frame.observation_uuid)]
    if set(retained.observation_uuid) != set(frame.observation_uuid) or retained.duplicate_group.isna().any():
        raise ValueError('Missing photo audit records for eligible observations.')
    for key in ('photo_id', 'duplicate_group'):
        if retained.groupby(key).observation_uuid.nunique().gt(1).any():
            raise ValueError(f'Shared {key} among eligible observations.')

    metadata = frame[METADATA].to_numpy(dtype=float)
    if not np.isfinite(metadata).all():
        raise ValueError('Location and month features must be available at prediction time.')
    return frame, np.column_stack((image[eligibility.to_numpy()], metadata)), pd.DataFrame(coverage)


def candidate_models(config):
    image = ('image', 'passthrough', slice(0, IMAGE_DIM))
    metadata = ('metadata', StandardScaler(), slice(IMAGE_DIM, IMAGE_DIM + len(METADATA)))
    # Equalize the training RMS norm of the standardized metadata block with the unit image norm.
    block_weight = {'metadata': len(METADATA) ** -0.5}
    for model, blocks in [('metadata_logistic', [metadata]), ('image_logistic', [image]),
                          ('fusion_logistic', [image, metadata])]:
        for c in sorted(config['logistic_c']):
            weights = block_weight if model != 'image_logistic' else None
            yield model, 'logistic', 'C', c, make_pipeline(
                ColumnTransformer(blocks, transformer_weights=weights),
                LogisticRegression(C=c, solver='lbfgs', max_iter=2000),
            )
    for neighbors in sorted(config['image_knn_neighbors']):
        yield 'image_knn', 'k-nearest neighbors', 'n_neighbors', neighbors, make_pipeline(
            ColumnTransformer([image]), KNeighborsClassifier(n_neighbors=neighbors, metric='cosine'),
        )
    yield 'majority', 'prior', None, None, DummyClassifier(strategy='prior')


def select_models(x_train, y_train, x_validation, y_validation, config):
    classes = np.unique(y_train)
    best = {}
    rows = []
    for model, family, parameter, value, estimator in candidate_models(config):
        estimator.fit(x_train, y_train)
        if not np.array_equal(estimator.classes_, classes):
            raise ValueError(f'Unexpected probability column order for {model}.')
        f1 = f1_score(y_validation, estimator.predict(x_validation), labels=classes,
                      average='macro', zero_division=0)
        row = dict(model=model, family=family, parameter=parameter, value=value,
                   validation_macro_f1=f1, selected=False)
        rows.append(row)
        # Candidates are ordered by increasing parameter value within each model.
        if model not in best or f1 > best[model][0]['validation_macro_f1']:
            best[model] = row, estimator
    for row, _ in best.values():
        row['selected'] = True
    search = pd.DataFrame(rows)
    return search, {model: estimator for model, (_, estimator) in best.items()}


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                            encoding='utf-8')


def main():
    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    frame, x, coverage = load_data()
    train = frame.split.eq('train').to_numpy()
    validation = frame.split.eq('validation').to_numpy()
    y = frame.species_id.to_numpy()
    classes = np.unique(y[train])
    if not 0 < config['rare_species_count'] < len(classes):
        raise ValueError('The rare-class cohort must be a nonempty proper subset of the training classes.')
    train_counts = frame.loc[train, 'species_id'].value_counts().rename('train_support')
    species = (frame.loc[train, ['species_id', 'species_name']].drop_duplicates()
               .set_index('species_id').join(train_counts).sort_index())
    if not species.index.is_unique:
        raise ValueError('Each training species ID must have a single scientific name.')
    rare = train_counts.sort_index().sort_values(kind='stable').index[:config['rare_species_count']]
    species['frequency_group'] = np.where(species.index.isin(rare), 'rare', 'frequent')
    for directory in (OUT, FIG, MODELS):
        directory.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        search, models = select_models(x[train], y[train], x[validation], y[validation], config)
        # Freeze the parameters and training-only estimators before scoring any test example.
        search.to_csv(OUT / 'model_selection.csv', index=False)
        for name, model in models.items():
            joblib.dump(model, MODELS / f'{name}.joblib', compress=3)
        probabilities = {}
        for split in ('validation', 'test'):
            mask = frame.split.eq(split).to_numpy()
            probabilities[split] = {name: model.predict_proba(x[mask]) for name, model in models.items()}
        tables, summary = benchmark(frame, species, probabilities, config)
    summary['image_dimension'] = IMAGE_DIM
    summary['metadata_features'] = METADATA
    for name, table in {'split_audit': coverage, 'species_groups': species.reset_index(), **tables}.items():
        table.to_csv(OUT / f'{name}.csv', index=False)
    plot_results(tables, species, FIG)
    write_json('summary.json', summary)
    write_json('input_checksums.json', {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (CONFIG, *INPUTS.values())
    })
    write_json('environment.json', {
        'python': platform.python_version(), 'platform': platform.platform(),
        'packages': {name: importlib.metadata.version(name) for name in
                     ('numpy', 'pandas', 'pyarrow', 'scikit-learn', 'matplotlib',
                      'scipy', 'joblib', 'threadpoolctl', 'PyYAML')},
    })
    print(tables['benchmark'].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
