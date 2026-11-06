"""Reproduce Phase 1 tables and figures from a bounded historical export slice."""
import json

import duckdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ROOT, load_config
from . import data_loading as dl, data_validation as dv
from .preprocessing import add_lineage, concentration


def choose_species(candidates, cfg):
    """Preserve observed imbalance: select both ends of the eligible count range."""
    s = cfg['subset']
    eligible = candidates[
        (candidates.n_observations >= s['min_observations']) &
        (candidates.n_observers >= s['min_observers']) &
        (candidates.n_years >= s['min_years']) &
        (candidates.n_months >= s['min_months']) &
        (candidates.n_cells >= s['min_cells']) &
        (candidates.top_observer_share <= s['max_observer_share'])
    ].sort_values(['n_observations', 'species_id'], ascending=[False, True])
    k = s['species_count']
    if len(eligible) < k:
        raise ValueError(f'Only {len(eligible)} eligible species; {k} required')
    return pd.concat([eligible.head(k // 2), eligible.tail(k - k // 2)])


def split_diagnostic(frame, seed=193):
    """Frozen support-only choice: disjoint test blocks and observer groups."""
    f = frame.copy()
    f['block'] = (np.floor(f.latitude / 2).astype(int).astype(str) + ':' +
                  np.floor(f.longitude / 2).astype(int).astype(str))
    rng = np.random.default_rng(seed)
    observers = sorted(f.observer_id.unique())
    blocks = sorted(f.block.unique())
    ob = f.observer_id.map(dict(zip(observers, rng.random(len(observers)))))
    cell = f.block.map(dict(zip(blocks, rng.random(len(blocks)))))
    f['split'] = 'unused'
    f.loc[(cell >= .3) & (ob >= .45), 'split'] = 'train'
    f.loc[(cell >= .3) & (ob >= .3) & (ob < .45), 'split'] = 'validation'
    f.loc[(cell < .3) & (ob < .3), 'split'] = 'test'
    return f


def build():
    cfg = load_config()
    raw = ROOT / 'data/raw/phase1_source'
    out = ROOT / 'data/processed/phase1'
    report = ROOT / 'reports/phase1'
    figures = ROOT / 'figures/phase1'
    for path in [raw, out, report, figures]: path.mkdir(parents=True, exist_ok=True)
    c = duckdb.connect()
    structures, quality = [], []
    for table in dl.SCHEMAS:
        path = dl.download_source(cfg, table, raw)
        dl.load_table(c, path, table)
        n = c.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
        rejected = dl.rejected_rows(c, table)
        structures.append({'table': table, 'rows': n, 'columns': len(dl.SCHEMAS[table]), 'rejected_rows': rejected})
        if rejected:
            raise ValueError(f'{table}: {rejected} parse failures; inspect before continuing')
    pd.DataFrame(structures).to_csv(report/'source_tables.csv', index=False)
    pd.DataFrame([(t,k,v) for t,cols in dl.SCHEMAS.items() for k,v in cols.items()],
                 columns=['table','column','type']).to_csv(report/'schema.csv', index=False)
    quality += [dv.run_row_checks(c,'observations',dv.observation_row_checks(cfg['source']['snapshot_date'])),
                dv.observation_table_checks(c,'observations','taxa','observers'),
                dv.run_row_checks(c,'photos',dv.photo_row_checks()),
                dv.photo_table_checks(c,'photos','observations'),
                pd.DataFrame([dv.observations_without_photos(c,'observations','photos')]),
                dv.taxa_checks(c,'taxa'),dv.observer_checks(c,'observers')]
    pd.concat(quality).to_csv(report/'source_quality.csv', index=False)
    # Only bird taxa need lineage derivation; include their species ancestors.
    taxa = c.execute("SELECT * FROM taxa WHERE taxon_id=3 OR ('/'||ancestry||'/') LIKE '%/3/%'").df()
    lineage = add_lineage(taxa)
    c.register('lineage',lineage)
    a,b = cfg['subset']['bounds']['latitude']; d,e = cfg['subset']['bounds']['longitude']
    start,end = cfg['subset']['dates']
    acc = cfg['subset']['max_accuracy_m']
    c.execute(f'''CREATE TABLE candidate_observations AS
        SELECT o.*, CAST(l.species_id AS BIGINT) species_id, s.name species_name
        FROM observations o JOIN lineage l USING(taxon_id)
        JOIN taxa s ON s.taxon_id=l.species_id
        WHERE l.active AND s.active AND s.rank='species' AND quality_grade='research'
        AND o.observer_id IS NOT NULL
        AND latitude BETWEEN {a} AND {b} AND longitude BETWEEN {d} AND {e}
        AND TRY_CAST(observed_on AS DATE) BETWEEN '{start}' AND '{end}'
        AND (positional_accuracy IS NULL OR positional_accuracy BETWEEN 0 AND {acc})''')
    # Avoid ambiguous shared photo IDs, incompatible licenses, missing dimensions.
    c.execute('''CREATE TABLE usable_photos AS SELECT p.* FROM photos p
        JOIN (SELECT photo_id FROM photos GROUP BY photo_id HAVING count(*)=1) u USING(photo_id)
        WHERE p.photo_id IS NOT NULL AND p.photo_uuid IS NOT NULL
        AND lower(extension) IN ('jpg','jpeg','png')
        AND license IN ('CC0','CC-BY','CC-BY-NC','CC-BY-SA','CC-BY-NC-SA')
        AND width>0 AND height>0 AND greatest(width,height)>=224''')
    frame = c.execute('''SELECT o.* FROM candidate_observations o WHERE EXISTS
        (SELECT 1 FROM usable_photos p WHERE p.observation_uuid=o.observation_uuid)''').df()
    frame['date'] = pd.to_datetime(frame.observed_on)
    frame['year'] = frame.date.dt.year; frame['month'] = frame.date.dt.month
    frame['cell'] = np.floor(frame.latitude).astype(int).astype(str)+':'+np.floor(frame.longitude).astype(int).astype(str)
    candidates = frame.groupby(['species_id','species_name']).agg(
        n_observations=('observation_uuid','nunique'), n_observers=('observer_id','nunique'),
        n_years=('year','nunique'),n_months=('month','nunique'),n_cells=('cell','nunique')).reset_index()
    top = frame.groupby(['species_id','observer_id']).size().groupby(level=0).max()
    candidates['top_observer_share'] = candidates.species_id.map(top)/candidates.n_observations
    selected = choose_species(candidates,cfg)
    candidates['selected'] = candidates.species_id.isin(selected.species_id)
    candidates.to_csv(report/'candidate_species.csv',index=False)
    frame = frame[frame.species_id.isin(selected.species_id)].copy().sort_values('observation_uuid')
    if frame.observation_uuid.duplicated().any(): raise ValueError('Duplicate observation UUID')
    selected.to_csv(report/'selected_species.csv',index=False)
    c.register('selected_observations',frame)
    photos = c.execute('''SELECT p.*,coalesce(nullif(u.name,''),u.login,cast(p.observer_id AS VARCHAR)) attribution
        FROM usable_photos p JOIN selected_observations o USING(observation_uuid)
        LEFT JOIN observers u ON p.observer_id=u.observer_id ORDER BY p.photo_id''').df()
    frame['n_photos'] = frame.observation_uuid.map(photos.groupby('observation_uuid').size())
    frame.to_parquet(out/'observations.parquet',index=False)
    photos.to_parquet(out/'photos.parquet',index=False)
    # Audit actual selected rows with the same checks, after eligibility filters.
    c.register('final_observations',frame); c.register('final_photos',photos)
    pd.concat([dv.run_row_checks(c,'final_observations',dv.observation_row_checks(cfg['source']['snapshot_date'])),
               dv.observation_table_checks(c,'final_observations','taxa','observers'),
               dv.run_row_checks(c,'final_photos',dv.photo_row_checks()),
               dv.photo_table_checks(c,'final_photos','final_observations')]).to_csv(report/'subset_quality.csv',index=False)
    frame[['latitude','longitude','positional_accuracy','n_photos']].describe(percentiles=[.25,.5,.75,.95]).to_csv(report/'numeric_summary.csv')
    month=pd.crosstab(frame.species_name,frame.month).reindex(columns=range(1,13),fill_value=0)
    year=pd.crosstab(frame.species_name,frame.year)
    month.to_csv(report/'species_month.csv');year.to_csv(report/'species_year.csv')
    cells=frame.groupby('cell').size().sort_values(ascending=False)
    observers=frame.groupby('observer_id').size().sort_values(ascending=False)
    diag=split_diagnostic(frame, cfg["split"]["seed"])
    support=pd.crosstab(diag.species_name,diag.split).reindex(columns=['train','validation','test','unused'],fill_value=0)
    support.to_csv(report/'split_feasibility.csv')
    diag[['observation_uuid','block','split']].to_parquet(out/'provisional_split.parquet',index=False)
    counts=selected.n_observations
    facts={'snapshot':cfg['source']['snapshot_date'],'sampling':'first 8000000 compressed bytes of each large table; nonrandom historical convenience slice',
           'observations':len(frame),'photos':len(photos),'observers':frame.observer_id.nunique(),
           'species':frame.species_id.nunique(),'source_taxa_in_subset':frame.taxon_id.nunique(),
           'date_min':str(frame.date.min().date()),'date_max':str(frame.date.max().date()),
           'cells_1degree':len(cells),'imbalance_max_min':float(counts.max()/counts.min()),
           'largest_class_share':float(counts.max()/len(frame)),
           'observer_concentration':concentration(observers),'cell_concentration':concentration(cells),
           'missing_accuracy':int(frame.positional_accuracy.isna().sum()),
           'provisional_split_counts':diag.split.value_counts().to_dict(),
           'provisional_min_support':support.min().to_dict(),
           'source_tsv_sha256':{t:v['tsv_sha256'] for t,v in cfg['source']['tables'].items()}}
    (report/'summary.json').write_text(json.dumps(facts,indent=2,default=int)+'\n')
    plt.rcParams.update({'font.size':10,'figure.dpi':130})
    fig,ax=plt.subplots(figsize=(9,4));ordered=selected.sort_values('n_observations')
    ax.barh(ordered.species_name,ordered.n_observations,color='#427b94');ax.set_xlabel('Observations');fig.tight_layout();fig.savefig(figures/'class_counts.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    frame.groupby('year').size().plot.bar(ax=axes[0],color='#427b94',rot=0);axes[0].set_ylabel('Observations')
    frame.groupby('month').size().reindex(range(1,13),fill_value=0).plot.bar(ax=axes[1],color='#427b94',rot=0)
    fig.tight_layout();fig.savefig(figures/'time_counts.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.2));z=month.div(month.sum(axis=1),axis=0)
    im=ax.imshow(z,aspect='auto',cmap='Blues');ax.set_yticks(range(len(z)),z.index);ax.set_xticks(range(12),range(1,13));ax.set_xlabel('Month');fig.colorbar(im,ax=ax,label='Share within species');fig.tight_layout();fig.savefig(figures/'species_month.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.8));coords=[list(map(int,x.split(':'))) for x in cells.index]
    ax.scatter([x[1]+.5 for x in coords],[x[0]+.5 for x in coords],s=10+cells.values*2,c=cells.values,cmap='viridis',alpha=.75)
    ax.set(xlabel='Longitude (1-degree cell centre)',ylabel='Latitude',title='Sampling density: aggregated cells, not precise locations');ax.set_xlim(-126,-65);ax.set_ylim(24,51)
    fig.tight_layout();fig.savefig(figures/'spatial_counts.png');plt.close(fig)
    # Two-variable geographic association, normalized within species.
    geo=pd.crosstab(frame.species_name,pd.cut(frame.longitude,[-126,-110,-95,-65],labels=['West','Central','East']))
    geo.to_csv(report/'species_region.csv')
    fig,ax=plt.subplots(figsize=(9,4));geo.div(geo.sum(axis=1),axis=0).plot.barh(stacked=True,ax=ax);ax.set_xlabel('Share within species');ax.set_ylabel('');ax.legend(loc='lower right');fig.tight_layout();fig.savefig(figures/'species_region.png');plt.close(fig)
    # One image per class for the file audit; selection is deterministic and not quality-ranked.
    sample=photos.merge(frame[['observation_uuid','species_id','species_name']],on='observation_uuid').sort_values('photo_id').groupby('species_id',sort=True).head(1).copy()
    sample['url']=[cfg['source']['photo_url_template'].format(photo_id=p,extension=e,size='medium') for p,e in zip(sample.photo_id,sample.extension)]
    sample[['photo_id','observation_uuid','species_id','species_name','extension','license','attribution','url']].to_csv(out/'image_sample.csv',index=False)
    print(json.dumps(facts,indent=2,default=int))
    c.close()


if __name__=='__main__': build()
