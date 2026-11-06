"""Download and validate one deterministically selected image per species."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import requests
import pandas as pd
from .config import ROOT
from .data_validation import check_image_file


def audit_one(row):
    path=ROOT/'data/samples'/f'{row.photo_id}.{row.extension}'
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        if not path.exists():
            with requests.get(row.url,stream=True,timeout=(30,60)) as r:
                r.raise_for_status()
                body=r.raw.read(5_000_001)
            if len(body)>5_000_000: raise ValueError('Image exceeds 5 MB limit')
            partial=path.with_suffix('.part');partial.write_bytes(body);partial.replace(path)
        result=check_image_file(path)
    except (requests.RequestException,ValueError,OSError) as e:
        result={'ok':False,'error':str(e)}
    result.pop('path',None)
    result.update(photo_id=row.photo_id,species_id=row.species_id,
                  license=row.license,source_url=row.url)
    if path.exists(): result['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def main():
    rows=pd.read_csv(ROOT/'data/processed/phase1/image_sample.csv')
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(audit_one,rows.itertuples(index=False)))
    pd.DataFrame(results).to_csv(ROOT/'reports/phase1/image_audit.csv',index=False)
    print(f'{sum(r["ok"] for r in results)}/{len(results)} sampled files decoded')
    if not all(r['ok'] for r in results): raise RuntimeError('Some sample images failed; see image_audit.csv')


if __name__=='__main__':main()
