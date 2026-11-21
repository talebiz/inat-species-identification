"""Fixed image features and training-only exploratory pattern discovery.

Run from the project root: python -m src.phase2
All learned transformations are fitted to training observations only.
"""
from __future__ import annotations
import hashlib
import json
import platform
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.metadata

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
import torchvision
import yaml
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler, normalize
from torchvision.models import ResNet18_Weights, resnet18

from .config import ROOT

OUT = ROOT / 'reports/phase2'
DATA = ROOT / 'data/processed/phase2'
FIG = ROOT / 'figures/phase2'
MODELS = ROOT / 'models/phase2'
IMAGES = ROOT / 'data/images/phase2'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(value, path):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def read_inputs():
    obs = pd.read_parquet(ROOT / 'data/processed/phase1/observations.parquet')
    photos = pd.read_parquet(ROOT / 'data/processed/phase1/photos.parquet')
    split = pd.read_parquet(ROOT / 'data/processed/phase1/provisional_split.parquet')
    print('Input columns:', obs.columns.tolist(), photos.columns.tolist(), split.columns.tolist(), flush=True)
    return obs, photos, split


def download_photo(row):
    target = IMAGES / f'{row.photo_id}.{row.extension}'
    url = f'https://inaturalist-open-data.s3.amazonaws.com/photos/{row.photo_id}/medium.{row.extension}'
    result = {'photo_id': row.photo_id, 'source_url': url, 'path': str(target.relative_to(ROOT))}
    for attempt in range(3):
        try:
            if not target.exists():
                sample = ROOT / 'data/samples' / target.name
                if sample.exists():
                    shutil.copyfile(sample, target)
                else:
                    with requests.get(url, timeout=(15, 45)) as response:
                        response.raise_for_status()
                        if len(response.content) > 5_000_000:
                            raise ValueError('Image exceeds 5 MB')
                        partial = target.with_suffix('.part')
                        partial.write_bytes(response.content)
                        partial.replace(target)
            with Image.open(target) as source:
                rgb = ImageOps.exif_transpose(source).convert('RGB')
                rgb.load()
                width, height = rgb.size
                small = np.asarray(rgb.resize((32, 32)).convert('L'), dtype=float)
                coeff = dctn(small, type=2, norm='ortho')[:8, :8].flatten()
                # Ignore the DC coefficient; store 63 low-frequency bits.
                bits = coeff[1:] > np.median(coeff[1:])
                phash = sum(int(bit) << i for i, bit in enumerate(bits))
                pixels = hashlib.sha256(f'{width}x{height}'.encode() + rgb.tobytes()).hexdigest()
                result.update(ok=True, width=width, height=height, sha256=digest(target),
                              pixel_sha256=pixels, phash=f'{phash:016x}',
                              brightness=float(small.mean()/255), contrast=float(small.std()/255), error='')
            return result
        except (requests.RequestException, OSError, ValueError) as error:
            result.update(ok=False, error=str(error))
            if target.exists():
                target.unlink()
            if attempt < 2:
                time.sleep(attempt + 1)
    return result


def download_and_audit(photos, config):
    with ThreadPoolExecutor(max_workers=config['download_workers']) as pool:
        results = []
        for i, result in enumerate(pool.map(download_photo, photos.itertuples(index=False)), 1):
            results.append(result)
            if i % 100 == 0:
                print(f'Images audited: {i}/{len(photos)}', flush=True)
    audit = pd.DataFrame(results)
    audit.to_csv(OUT / 'image_audit.csv', index=False)
    print(f'Images decoded: {int(audit.ok.sum())}/{len(audit)}', flush=True)
    return audit


def duplicate_audit(photos, audit, config):
    available = photos.merge(audit[audit.ok], on='photo_id', validate='one_to_one').reset_index(drop=True)
    pairs = []
    parent = list(range(len(available)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        parent[find(b)] = find(a)
    hashes = [int(x, 16) for x in available.phash]
    pixel_hashes = available.pixel_sha256.tolist()
    for i in range(len(available)):
        for j in range(i):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            exact = pixel_hashes[i] == pixel_hashes[j]
            if exact or distance <= config['near_duplicate_phash_distance']:
                a, b = available.iloc[j], available.iloc[i]
                union(i, j)
                pairs.append({'photo_id_a':a.photo_id, 'photo_id_b':b.photo_id,
                              'observation_a':a.observation_uuid, 'observation_b':b.observation_uuid,
                              'kind':'exact_pixels' if exact else 'phash_candidate', 'phash_distance':distance,
                              'cross_observation':a.observation_uuid != b.observation_uuid})
    pd.DataFrame(pairs, columns=['photo_id_a','photo_id_b','observation_a','observation_b','kind',
                                'phash_distance','cross_observation']).to_csv(OUT / 'duplicate_pairs.csv', index=False)
    available['duplicate_group'] = [find(i) for i in range(len(available))]
    return available


def extract_embeddings(available, config):
    weights = ResNet18_Weights.IMAGENET1K_V1
    torch.hub.set_dir(str(ROOT / 'models/pretrained'))
    torch.set_num_threads(4)
    torch.manual_seed(config['seed'])
    torch.use_deterministic_algorithms(True)
    model = resnet18(weights=weights).eval()
    model.fc = torch.nn.Identity()
    transform = weights.transforms()
    checkpoint = ROOT / 'models/pretrained/checkpoints' / Path(weights.url).name
    signature = {'weights_sha256':digest(checkpoint), 'torchvision':torchvision.__version__,
                 'input':available[['photo_id','sha256']].to_dict('records'), 'transform':str(transform)}
    signature_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = DATA / 'photo_embeddings.npz'
    meta = DATA / 'embedding_signature.json'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())['signature_hash'] == signature_hash:
        vectors = np.load(cache)['embeddings']
    else:
        batches = []
        with torch.inference_mode():
            for start in range(0, len(available), config['batch_size']):
                batch = []
                for path in available.path.iloc[start:start+config['batch_size']]:
                    with Image.open(ROOT / path) as source:
                        batch.append(transform(ImageOps.exif_transpose(source).convert('RGB')))
                batches.append(model(torch.stack(batch)).cpu().numpy())
                if start % (config['batch_size'] * 5) == 0:
                    print(f'Embedding: {start}/{len(available)}', flush=True)
        vectors = np.concatenate(batches).astype('float32')
        np.savez_compressed(cache, photo_ids=available.photo_id.to_numpy(), embeddings=vectors)
        save_json({'signature_hash':signature_hash, **signature}, meta)
    save_json({'architecture':'resnet18', 'weights':'IMAGENET1K_V1', 'weights_url':weights.url,
               'weights_sha256':digest(checkpoint), 'output_dimension':512, 'layer':'global average pool before fc',
               'preprocessing':str(transform), 'exif_transpose':True, 'augmentation':False,
               'device':'cpu', 'aggregation':'L2-normalize each photo; mean per observation; L2-normalize mean'},
              OUT / 'embedding_model.json')
    return normalize(vectors)


def prepare_observations(obs, split, available, embeddings):
    # Retain original assignments. Duplicates are screened conservatively across observations.
    cols = ['observation_uuid', 'split']
    merged = obs.merge(split[cols], on='observation_uuid', validate='one_to_one')
    split_map = merged.set_index('observation_uuid')['split'].to_dict()
    rank = {'train':0, 'validation':1, 'test':2, 'excluded':3, 'discard':3, 'dropped':3}
    blocked = set()
    for _, group in available.groupby('duplicate_group'):
        uuids = group.observation_uuid.unique()
        if len(uuids) > 1:
            ordered = sorted(uuids, key=lambda u:(rank.get(split_map[u], 3), u))
            blocked.update(ordered[1:])
    vectors = []
    rows = []
    for uuid, group in available.groupby('observation_uuid', sort=True):
        row = merged.loc[merged.observation_uuid.eq(uuid)].iloc[0].to_dict()
        row['n_decoded_photos'] = len(group)
        row['representative_photo_id'] = int(group.sort_values('photo_id').iloc[0].photo_id)
        row['duplicate_excluded'] = uuid in blocked
        rows.append(row)
        vectors.append(embeddings[group.index].mean(axis=0))
    frame = pd.DataFrame(rows)
    x = normalize(np.stack(vectors)).astype('float32')
    frame['analysis_eligible'] = ~frame.duplicate_excluded & frame.split.isin(['train','validation','test'])
    dates = pd.to_datetime(frame.observed_on, errors='raise')
    frame['month_sin'] = np.sin(2*np.pi*(dates.dt.month - 1)/12)
    frame['month_cos'] = np.cos(2*np.pi*(dates.dt.month - 1)/12)
    lat, lon = np.radians(frame.latitude), np.radians(frame.longitude)
    frame['geo_x'] = np.cos(lat)*np.cos(lon)
    frame['geo_y'] = np.cos(lat)*np.sin(lon)
    frame['geo_z'] = np.sin(lat)
    frame['accuracy_missing'] = frame.positional_accuracy.isna().astype('int8')
    # Missing positional accuracy is unknown; no fabricated numerical accuracy is inserted.
    features = ['latitude','longitude','month_sin','month_cos','geo_x','geo_y','geo_z']
    if not np.isfinite(frame[features].to_numpy()).all():
        raise ValueError('Required location/date features must be finite; do not silently impute')
    train = frame.split.eq('train') & frame.analysis_eligible
    scaler = StandardScaler().fit(frame.loc[train, features])
    metadata = scaler.transform(frame[features]).astype('float32')
    joblib.dump(scaler, MODELS / 'metadata_scaler.joblib')
    frame.to_parquet(DATA / 'observations.parquet', index=False)
    np.savez_compressed(DATA / 'observation_embeddings.npz', observation_uuid=frame.observation_uuid.to_numpy(dtype=str), embeddings=x)
    np.savez_compressed(DATA / 'metadata_features.npz', observation_uuid=frame.observation_uuid.to_numpy(dtype=str),
                        features=metadata, feature_names=np.array(features))
    missing = merged[~merged.observation_uuid.isin(frame.observation_uuid)].copy()
    missing[['observation_uuid','split','species_id']].to_csv(OUT / 'unavailable_observations.csv', index=False)
    counts = merged.groupby('split').size().rename('phase1_count').to_frame()
    counts['decoded_observations'] = frame.groupby('split').size()
    counts['eligible_observations'] = frame[frame.analysis_eligible].groupby('split').size()
    counts.fillna(0).astype(int).to_csv(OUT / 'split_coverage.csv')
    return frame, x, train.to_numpy()


def plot_save(name):
    plt.savefig(FIG / name, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close()


def contact_sheet(frame, available, name, title, columns=3):
    n = len(frame)
    fig, axes = plt.subplots(int(np.ceil(n/columns)), columns, figsize=(columns*3.5, np.ceil(n/columns)*3.1), squeeze=False)
    photo_map = available.set_index('photo_id')
    for ax in axes.flat:
        ax.axis('off')
    for ax, row in zip(axes.flat, frame.itertuples()):
        photo = photo_map.loc[row.representative_photo_id]
        with Image.open(ROOT / photo.path) as image:
            ax.imshow(ImageOps.exif_transpose(image).convert('RGB'))
        label = getattr(row, 'review_id', f'C{row.cluster}')
        ax.set_title(f'{label} | {row.species_name}\nphoto {row.representative_photo_id}', fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    plot_save(name)


def discover(frame, x, train, available, config):
    xt = x[train]
    exploratory = frame.loc[train].copy().reset_index(drop=True)
    pca = PCA(n_components=config['pca_variance'], svd_solver='full').fit(xt)
    z = pca.transform(x)
    zt = z[train]
    joblib.dump(pca, MODELS / 'image_pca.joblib')
    candidates = []
    for k in config['cluster_candidates']:
        for seed in config['cluster_seeds']:
            km = KMeans(k, n_init=config['kmeans_n_init'], random_state=seed).fit(zt)
            candidates.append({'k':k,'seed':seed,'silhouette':silhouette_score(zt,km.labels_), 'inertia':km.inertia_})
    candidate = pd.DataFrame(candidates)
    candidate.to_csv(OUT / 'cluster_search.csv', index=False)
    scores = candidate.groupby('k').silhouette.agg(['mean','std']).reset_index()
    best = int(scores.sort_values(['mean','k'], ascending=[False,True]).iloc[0].k)
    km = KMeans(best, n_init=config['kmeans_n_init'], random_state=config['seed']).fit(zt)
    joblib.dump(km, MODELS / 'kmeans.joblib')
    frame['cluster'] = km.predict(z)
    frame['pc1'], frame['pc2'] = z[:,0], z[:,1]
    frame.to_parquet(DATA / 'observations.parquet', index=False)
    np.savez_compressed(DATA / 'pca_features.npz', observation_uuid=frame.observation_uuid.to_numpy(dtype=str), features=z)
    exploratory = frame.loc[train].copy().reset_index(drop=True)
    lab = km.labels_
    stability = []
    for seed in config['cluster_seeds']:
        other = KMeans(best,n_init=config['kmeans_n_init'],random_state=seed).fit_predict(zt)
        stability.append({'change':'seed','value':seed,'ari':adjusted_rand_score(lab,other)})
        idx = np.random.default_rng(seed).choice(len(zt),int(len(zt)*config['stability_subsample_fraction']),replace=False)
        other = KMeans(best,n_init=config['kmeans_n_init'],random_state=seed).fit(zt[idx]).predict(zt)
        stability.append({'change':'80pct_training','value':seed,'ari':adjusted_rand_score(lab,other)})
    for variance in config['stability_variances']:
        alt = PCA(n_components=variance,svd_solver='full').fit_transform(xt)
        other = KMeans(best,n_init=config['kmeans_n_init'],random_state=config['seed']).fit_predict(alt)
        stability.append({'change':'pca_variance','value':variance,'ari':adjusted_rand_score(lab,other)})
    white = PCA(n_components=config['pca_variance'],svd_solver='full',whiten=True).fit_transform(xt)
    other = KMeans(best,n_init=config['kmeans_n_init'],random_state=config['seed']).fit_predict(white)
    stability.append({'change':'pca_whitening','value':1,'ari':adjusted_rand_score(lab,other)})
    pd.DataFrame(stability).to_csv(OUT / 'cluster_stability.csv', index=False)
    exploratory['genus'] = exploratory.species_name.str.split().str[0]
    exploratory['season'] = ((pd.to_datetime(exploratory.observed_on).dt.month % 12)//3).map({0:'Winter',1:'Spring',2:'Summer',3:'Autumn'})
    exploratory['region_analysis'] = pd.cut(exploratory.longitude,[-126,-110,-95,-65],labels=['West','Central','East']).astype(str)
    associations = []
    for column in ['species_id','genus','observer_id','region_analysis','season']:
        associations.append({'variable':column,'adjusted_mutual_information':adjusted_mutual_info_score(exploratory[column],lab)})
    pd.DataFrame(associations).to_csv(OUT / 'cluster_associations.csv', index=False)
    profiles = []
    for cluster, group in exploratory.groupby('cluster'):
        counts = group.species_name.value_counts()
        profiles.append({'cluster':cluster,'n':len(group),'dominant_species':counts.index[0],
                         'dominant_species_share':counts.iloc[0]/len(group),'n_species':group.species_id.nunique(),
                         'n_observers':group.observer_id.nunique(),'top_observer_share':group.observer_id.value_counts().iloc[0]/len(group),
                         'dominant_region':group.region_analysis.mode().iloc[0],
                         'dominant_season':group.season.mode().iloc[0],
                         'median_latitude':group.latitude.median(),'median_longitude':group.longitude.median()})
    pd.DataFrame(profiles).to_csv(OUT / 'cluster_profiles.csv', index=False)
    table = pd.crosstab(exploratory.species_name, exploratory.cluster)
    table.to_csv(OUT / 'species_cluster_counts.csv')
    table.div(table.sum(axis=1),axis=0).to_csv(OUT / 'species_cluster_proportions.csv')
    for column in ['region_analysis','season','genus']:
        pd.crosstab(exploratory[column],exploratory.cluster).to_csv(OUT / f'{column}_cluster_counts.csv')
    # Nearest-neighbour diagnostic only: no training or selection uses species labels.
    sim = xt @ xt.T
    same_observer = exploratory.observer_id.to_numpy()[:,None] == exploratory.observer_id.to_numpy()[None,:]
    sim[same_observer] = -np.inf
    nearest = sim.argmax(axis=1)
    exploratory['neighbour_species'] = exploratory.species_name.iloc[nearest].to_numpy()
    exploratory['neighbour_matches_species'] = exploratory.species_name.eq(exploratory.neighbour_species)
    counts_phase1 = pd.read_csv(ROOT / 'reports/phase1/selected_species.csv')
    frequent = set(counts_phase1.sort_values(['n_observations','species_id'],ascending=[False,True]).head(6).species_id)
    tail = []
    for sid, group in exploratory.groupby('species_id'):
        p = group.cluster.value_counts(normalize=True)
        tail.append({'species_id':sid,'species_name':group.species_name.iloc[0],
                     'frequency_group':'frequent' if sid in frequent else 'less_frequent',
                     'n_train':len(group),'dominant_cluster_share':p.max(),
                     'cluster_entropy':float(-(p*np.log2(p)).sum()),
                     'other_observer_neighbour_agreement':group.neighbour_matches_species.mean()})
    pd.DataFrame(tail).to_csv(OUT / 'class_mixing.csv',index=False)
    pd.crosstab(exploratory.species_name,exploratory.neighbour_species).to_csv(OUT / 'neighbour_species_counts.csv')
    # Outlier score is distance to the closest training centroid in retained PCA space.
    exploratory['centroid_distance'] = km.transform(zt).min(axis=1)
    q95 = float(np.quantile(exploratory.centroid_distance,.95))
    unusual = exploratory.sort_values(['centroid_distance','observation_uuid'],ascending=[False,True]).head(9).copy()
    unusual['review_id'] = [f'O{i+1}' for i in range(len(unusual))]
    unusual['review_note'] = ''
    unusual.to_csv(OUT / 'unusual_observations.csv',index=False)
    reps = []
    for cluster in range(best):
        idx = np.where(lab==cluster)[0]
        distances = np.linalg.norm(zt[idx]-km.cluster_centers_[cluster],axis=1)
        reps.extend(idx[np.argsort(distances)[:3]])
    representatives = exploratory.iloc[reps]
    representatives.to_csv(OUT / 'cluster_representatives.csv',index=False)
    contact_sheet(unusual, available,'unusual_samples.png','Training observations farthest from a cluster centre')
    contact_sheet(representatives,available,'cluster_representatives.png','Nearest training observations to each cluster centre')
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    plt.figure(figsize=(7,3.6)); plt.plot(np.arange(1,pca.n_components_+1),np.cumsum(pca.explained_variance_ratio_),color='#427b94')
    plt.axhline(.9,color='#d99a42',linestyle='--');plt.xlabel('Number of principal components');plt.ylabel('Cumulative explained variance');plt.ylim(0,1);plt.grid(alpha=.15)
    plot_save('pca_variance.png')
    plt.figure(figsize=(7,3.6));plt.errorbar(scores.k,scores['mean'],yerr=scores['std'],fmt='o-',capsize=3,color='#427b94');plt.axvline(best,color='#d99a42',linestyle='--');plt.xlabel('Number of clusters');plt.ylabel('Training silhouette (mean +/- SD)');plt.xticks(scores.k);plt.grid(alpha=.15)
    plot_save('cluster_selection.png')
    fig, ax = plt.subplots(figsize=(8,4.7))
    for i,(label,group) in enumerate(exploratory.groupby('species_name')):
        ax.scatter(group.pc1,group.pc2,s=16,alpha=.65,color=plt.get_cmap('tab20')(i),label=str(label))
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})');ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title('Image embedding structure | training only')
    ax.legend(fontsize=8,loc='center left',bbox_to_anchor=(1.01,.5))
    fig.tight_layout();plot_save('pca_structure.png')
    fig, axes = plt.subplots(1,2,figsize=(8,3.6))
    for name, ax in zip(['region_analysis','season'],axes):
        for i,(label,group) in enumerate(exploratory.groupby(name)):
            ax.scatter(group.pc1,group.pc2,s=13,alpha=.65,color=plt.get_cmap('tab10')(i),label=str(label))
        ax.set_xlabel('PC1');ax.set_ylabel('PC2');ax.set_title({'region_analysis':'Region','season':'Season'}[name])
        ax.legend(fontsize=9)
    fig.tight_layout();plot_save('pca_context.png')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    ordered=counts_phase1.species_name.tolist(); tab=table.reindex(ordered,fill_value=0)
    for ax,values,title in [(axes[0],tab,'Observation counts'),(axes[1],tab.div(tab.sum(axis=1),axis=0),'Within-species proportions')]:
        im=ax.imshow(values,aspect='auto',cmap='Blues');ax.set_yticks(range(len(tab)),tab.index,fontsize=8);ax.set_xticks(range(best),range(best));ax.set_xlabel('Cluster');ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.7)
    fig.tight_layout();plot_save('species_clusters.png')
    summary = {'n_train':int(train.sum()),'n_observations_decoded':len(frame),'n_eligible':int(frame.analysis_eligible.sum()),
               'pca_components':int(pca.n_components_),'variance_retained':float(pca.explained_variance_ratio_.sum()),
               'two_dimensional_variance':float(pca.explained_variance_ratio_[:2].sum()),
               'chosen_k':best,'silhouette_mean':float(scores.loc[scores.k.eq(best),'mean'].iloc[0]),
               'silhouette_final':float(silhouette_score(zt,lab)),'outlier_distance_q95':q95,
               'n_above_q95':int((exploratory.centroid_distance>q95).sum()),
               'exploration_scope':'eligible training observations only; validation/test assignments saved without scoring',
               'n_duplicate_excluded':int(frame.duplicate_excluded.sum())}
    save_json(summary,OUT / 'summary.json')
    print(json.dumps(summary,indent=2),flush=True)


def main():
    for directory in [OUT,DATA,FIG,MODELS,IMAGES]:directory.mkdir(parents=True,exist_ok=True)
    config = yaml.safe_load((ROOT / 'configs/phase2_config.yaml').read_text())
    obs, photos, split = read_inputs()
    audit = download_and_audit(photos, config)
    available = duplicate_audit(photos,audit,config)
    embeddings = extract_embeddings(available,config)
    frame,x,train = prepare_observations(obs,split,available,embeddings)
    discover(frame,x,train,available,config)
    available.to_parquet(DATA / 'photo_manifest.parquet',index=False)
    # Attribution accompanies every downloaded photograph, including sample sheets.
    available.to_csv(OUT / 'photo_attribution.csv',index=False)
    versions = {name:importlib.metadata.version(name) for name in ['numpy','pandas','pyarrow','matplotlib','scikit-learn','torch','torchvision','Pillow','requests','PyYAML','joblib','scipy']}
    save_json({'python':platform.python_version(),'platform':platform.platform(),'packages':versions},OUT / 'environment.json')
    save_json({str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'configs/phase2_config.yaml', *sorted((ROOT/'data/processed/phase1').glob('*.parquet'))]},OUT / 'input_checksums.json')


if __name__ == '__main__':
    main()
