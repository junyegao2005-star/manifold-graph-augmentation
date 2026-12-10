"""Balanced experiments: 12 clouds per manifold, matched data across methods."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from . import graph_algorithm as graph
from .datasets import sample,ORDER,LABELS,DIMS

ROOT=Path(__file__).resolve().parents[1]
ALPHAS=(0.,.1,.25,.5)
GRAPH_SHA='fc1bbe2e8f94b761bd9ff2cdfb2f44bd8dc7b109ce1852d5c8ff3031ade77903'
KEYS=['family','n','seed','alpha','noise_draw','method']


def radius12(clean):
    d=cdist(clean,clean);np.fill_diagonal(d,np.inf)
    return float(np.median(np.partition(d,11,axis=1)[:,11]))


def noise_for(noise_seed,seed,draw,shape):
    return np.random.default_rng(np.random.SeedSequence([noise_seed,seed,draw])).standard_normal(shape)


def worker(job):
    family,n,seed,noise_seed,mode=job
    clean,truth,_,_=sample(family,n,seed)
    r12=radius12(clean)
    rows=[]
    for draw in ([0] if mode=='clean' else [1] if mode=='noise' else range(2)):
        noise=np.zeros_like(clean) if draw==0 else noise_for(noise_seed,seed,draw,clean.shape)
        for alpha in ([0.] if draw==0 else ALPHAS[1:]):
            observed=clean+alpha*r12/np.sqrt(32)*noise
            metadata={'alpha':alpha,'noise_draw':draw,'clean_12nn_radius':r12,
                      'noise_seed':noise_seed,'coordinate_sigma':alpha*r12/np.sqrt(32),
                      'observed_sha256':hashlib.sha256(observed.tobytes()).hexdigest()}
            rows+=graph.compare_graphs((family,n,seed),observed,truth,metadata)
    return rows


def verify(d):
    # Structural checks only; no previously computed results are required.
    assert not d.duplicated(KEYS).any()
    assert d.groupby(KEYS[:-1]).size().eq(len(graph.METHODS)).all()
    assert d.groupby(['family','alpha','method']).size().eq(12).all()
    assert d.groupby(['family','n','alpha','method']).size().eq(6).all()
    assert len(d)==96*len(d.alpha.unique())*len(graph.METHODS)
    budgets=d.pivot(index=KEYS[:-1],columns='method',values='edges')
    assert budgets['Matched shortest'].eq(budgets['PCA adaptive']).all()
    assert d.groupby(KEYS[:-1]).observed_sha256.nunique().eq(1).all()
    assert d.pca_scales.eq('24,48,96').all()
    assert np.isfinite(d.nrmse).all()
    return {'method_measurements':len(d),
            'same_observations_for_four_methods':True,'matched_edge_budgets':True,
            'algorithm_sha256':GRAPH_SHA,'balanced_cloud_counts':True,
            'pca_scales_for_dimension_and_tangent':[24,48,96],
            'direct_pca_projectors':True,'projector_smoothing':False}


def summarize(d):
    out=ROOT/'summary';out.mkdir(exist_ok=True)
    cloud=d.groupby(['family','n','seed','alpha','method'],as_index=False).agg(
        nrmse=('nrmse','mean'),common_pair_fraction=('common_pair_fraction','mean'),
        pca_rank_min=('pca_dimension','min'),pca_rank_max=('pca_dimension','max'))
    cloud.to_csv(out/'per_cloud_means.csv',index=False)
    family=cloud.groupby(['family','alpha','method'],as_index=False).agg(
        mean_nrmse_pct=('nrmse','mean'),std_over_clouds_pct=('nrmse','std'),clouds=('seed','size'),
        common_reachable_pair_fraction=('common_pair_fraction','mean'),
        pca_rank_min=('pca_rank_min','min'),pca_rank_max=('pca_rank_max','max'))
    family.to_csv(out/'per_manifold_results.csv',index=False)
    macro=family.groupby(['alpha','method'],as_index=False).mean_nrmse_pct.mean()
    macro.to_csv(out/'equal_manifold_average.csv',index=False)
    blocks=[]
    for alpha in sorted(family.alpha.unique()):
        block=family[family.alpha==alpha].pivot(index='family',columns='method',values='mean_nrmse_pct').reindex(ORDER)[list(graph.METHODS)]
        block.index=[f'{name} (d={dim})' for name,dim in zip(LABELS,DIMS)]
        block.loc['Equal-manifold average']=macro[macro.alpha==alpha].set_index('method').mean_nrmse_pct
        block.to_csv(out/f'table_alpha_{alpha:g}.csv',float_format='%.10f')
        blocks.append({'alpha':alpha,'columns':list(block.columns),'rows':[{'label':label,'values':list(row)} for label,row in block.iterrows()]})
    (out/'slide_tables.json').write_text(json.dumps(blocks,indent=2))
    print(macro.pivot(index='alpha',columns='method',values='mean_nrmse_pct').round(6).to_string(),flush=True)
    return family,macro


def main(mode='both'):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    assert hashlib.sha256(Path(graph.__file__).read_bytes()).hexdigest()==GRAPH_SHA
    assert graph.PCA_SCALES==(24,48,96)
    registry=pd.read_csv(ROOT/'seed_registry.csv')
    assert registry.groupby('family').size().eq(12).all() and len(registry)==96
    jobs=[(r.family,int(r.n),int(r.seed),int(r.noise_seed),mode) for r in registry.itertuples()]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(worker,jobs),1):
            rows+=result
            if i%8==0:print(f'{mode}: {i}/{len(jobs)} clean parent clouds',flush=True)
    d=pd.DataFrame(rows)
    report=verify(d)
    for which in ['clean','noise']:
        part=d[d.alpha.eq(0) if which=='clean' else d.alpha.gt(0)]
        if not len(part):continue
        path=ROOT/('01_clean' if which=='clean' else '02_noise')/'results'
        path.mkdir(parents=True,exist_ok=True)
        part.to_csv(path/'measurements.csv',index=False)
    summarize(d)
    (ROOT/'summary/verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
