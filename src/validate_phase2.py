"""Check saved phase-two artifacts against the fixed split and training rows."""
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from .config import ROOT


def main():
    data = ROOT/'data/processed/phase2'
    reports = ROOT/'reports/phase2'
    frame = pd.read_parquet(data/'observations.parquet')
    split = pd.read_parquet(ROOT/'data/processed/phase1/provisional_split.parquet')
    original = pd.read_parquet(ROOT/'data/processed/phase1/observations.parquet')
    inputs = json.loads((reports/'input_checksums.json').read_text())
    for name, expected in inputs.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    joined = frame.merge(split,on='observation_uuid',suffixes=('_new','_original'),validate='one_to_one')
    assert joined.split_new.equals(joined.split_original), 'Original split changed'
    assert frame.observation_uuid.is_unique
    train = frame.split.eq('train') & frame.analysis_eligible
    eligible = frame[frame.analysis_eligible].merge(split[['observation_uuid','block']],on='observation_uuid')
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not set(eligible.loc[eligible.split.eq(a),'observer_id']) & set(eligible.loc[eligible.split.eq(b),'observer_id'])
    assert not set(eligible.loc[eligible.split.eq('test'),'block']) & set(eligible.loc[eligible.split.isin(['train','validation']),'block'])
    embeddings = np.load(data/'observation_embeddings.npz')
    assert np.array_equal(embeddings['observation_uuid'], frame.observation_uuid.to_numpy(dtype=str))
    x = embeddings['embeddings']
    assert x.shape == (len(frame),512)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
    pca = joblib.load(ROOT/'models/phase2/image_pca.joblib')
    np.testing.assert_allclose(pca.mean_,x[train].mean(axis=0),atol=1e-6)
    assert pca.n_samples_ == train.sum()
    saved = np.load(data/'pca_features.npz')['features']
    np.testing.assert_allclose(pca.transform(x),saved,atol=1e-6)
    metadata = np.load(data/'metadata_features.npz')
    scaler = joblib.load(ROOT/'models/phase2/metadata_scaler.joblib')
    np.testing.assert_allclose(scaler.mean_,frame.loc[train,metadata['feature_names']].mean().to_numpy(),atol=1e-7)
    np.testing.assert_allclose(metadata['features'][train].mean(axis=0),0,atol=1e-5)
    km = joblib.load(ROOT/'models/phase2/kmeans.joblib')
    assert np.array_equal(km.predict(saved),frame.cluster)
    # Candidate tables and interpretation examples must contain training information only.
    for file in ['unusual_observations.csv','cluster_representatives.csv']:
        examples = pd.read_csv(reports/file)
        assert set(examples.observation_uuid) <= set(frame.loc[train,'observation_uuid'])
    search = pd.read_csv(reports/'cluster_search.csv')
    chosen = int(search.groupby('k').silhouette.mean().sort_values(ascending=False).index[0])
    assert chosen == km.n_clusters
    manifest = pd.read_parquet(data/'photo_manifest.parquet')
    retained = manifest[manifest.observation_uuid.isin(frame.loc[frame.analysis_eligible,'observation_uuid'])]
    assert retained.groupby('duplicate_group').observation_uuid.nunique().max() <= 1
    pairs = pd.read_csv(reports/'duplicate_pairs.csv')
    result = {'input_checksums':'passed','original_split':'passed','observer_and_test_block_separation':'passed',
              'embedding_alignment_and_norm':'passed','training_only_pca_and_scaler':'passed',
              'saved_transform_and_clusters':'passed','training_only_examples':'passed',
              'duplicate_group_separation':'passed','n_original_observations':len(original),
              'n_decoded_observations':len(frame),'n_train_eligible':int(train.sum()),'n_duplicate_pairs':len(pairs)}
    (reports/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
