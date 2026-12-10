"""PPT algorithm: the same PCA fits at k=24,48,96 estimate d and tangents.

Projectors use the leading d-hat eigenvectors of the stated sample covariance.
No extra tangent neighborhoods, neighbor reordering, or projector smoothing.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra,connected_components

PCA_SCALES=(24,48,96)
RELATIVE_CUTOFF=.30
TANGENT_CUTOFF=.40
DIMENSION_GATE=4
BASE_K=12
CANDIDATE_K=24
AMBIENT=32
METHODS=('12-NN','24-NN','Matched shortest','PCA adaptive')
DIMENSIONS={'swiss':2,'s_gap':2,'cap':6,'clifford':8,
            'euler_spiral':1,'s_curve':2,'affine3':3,'catenary_plane':2}


def neighborhoods(points):
    distances=cdist(points,points)
    np.fill_diagonal(distances,np.inf)
    order=np.argsort(distances,axis=1,kind='stable')[:,:max(PCA_SCALES)]
    return distances,order


def fit_pca(points,order):
    """One covariance/eigendecomposition per point and stated PCA scale.

    Return the global dimension estimate and descending eigenvector bases.
    Eigenvalues and eigenvectors from these SAME fits serve both steps.
    """
    bases={};counts=[]
    for k in PCA_SCALES:
        patch=points[order[:,:k]].copy()
        patch-=patch.mean(axis=1,keepdims=True)
        covariance=(patch.transpose(0,2,1)@patch)/(k-1)
        values,vectors=np.linalg.eigh(covariance)
        values=values[:,::-1];vectors=vectors[:,:,::-1]
        counts.append(np.sum(values>RELATIVE_CUTOFF*values[:,:1],axis=-1))
        bases[k]=vectors
    rank=max(1,int(np.floor(np.median(np.stack(counts))+.5)))
    return rank,bases


def tangent_scores(points,bases,rank,a,b):
    """Maximum squared sine residual over both endpoints and all three scales."""
    chord=points[b]-points[a]
    squared_length=np.einsum('ed,ed->e',chord,chord)
    if np.any(squared_length<=0):raise ValueError('Duplicate points in a candidate edge')
    score=np.zeros(len(a))
    for k in PCA_SCALES:
        Q=bases[k][:,:,:rank]
        for endpoint in (a,b):
            projected=np.einsum('ed,edr->er',chord,Q[endpoint])
            residual=np.maximum(0,squared_length-np.einsum('er,er->e',projected,projected))
            score=np.maximum(score,residual/squared_length)
    return score


def build_graphs(points):
    """Build all four masks from identical observed Euclidean distances."""
    distances,order=neighborhoods(points)
    rank,bases=fit_pca(points,order)
    directed_rank=np.full((len(points),len(points)),CANDIDATE_K+1,dtype=np.uint8)
    directed_rank[np.arange(len(points))[:,None],order[:,:CANDIDATE_K]]=np.arange(1,CANDIDATE_K+1)
    undirected_rank=np.minimum(directed_rank,directed_rank.T)
    a,b=np.nonzero(np.triu(undirected_rank<=CANDIDATE_K,1))
    base=undirected_rank[a,b]<=BASE_K
    candidates=np.flatnonzero(~base)
    lengths=distances[a,b]
    scores=np.full(len(a),np.nan)
    if rank<DIMENSION_GATE:
        scores[candidates]=tangent_scores(points,bases,rank,a[candidates],b[candidates])
        accepted=candidates[scores[candidates]<=TANGENT_CUTOFF]
    else:
        accepted=candidates
    adaptive=base.copy();adaptive[accepted]=True
    matched=base.copy()
    shortest=candidates[np.argsort(lengths[candidates],kind='stable')]
    matched[shortest[:len(accepted)]]=True
    masks=[base,np.ones(len(a),dtype=bool),matched,adaptive]
    assert masks[2].sum()==masks[3].sum()
    return a,b,lengths,masks,rank,float(len(accepted)/len(candidates)),scores


def compare_graphs(job,points,truth,metadata):
    family,n,seed=job
    a,b,lengths,masks,rank,acceptance,_=build_graphs(points)
    pairs=np.triu_indices(n,1)
    cache={};paths={};components={}
    for method,mask in zip(METHODS,masks):
        key=np.packbits(mask).tobytes()
        if key not in cache:
            graph=csr_matrix((lengths[mask],(a[mask],b[mask])),shape=(n,n))
            cache[key]=(dijkstra(graph,directed=False)[pairs],
                        connected_components(graph,directed=False,return_labels=False))
        paths[method],components[method]=cache[key]
    finite=np.logical_and.reduce([np.isfinite(paths[m]) for m in METHODS])
    assert np.array_equal(finite,np.isfinite(paths['12-NN']))
    assert np.all(paths['24-NN'][finite]<=paths['PCA adaptive'][finite]+1e-10)
    assert np.all(paths['PCA adaptive'][finite]<=paths['12-NN'][finite]+1e-10)
    normalizer=np.linalg.norm(truth[finite]);signed_normalizer=np.sum(truth[finite])
    info=dict(family=family,d=DIMENSIONS[family],D=points.shape[1],n=n,seed=seed,
              pca_dimension=rank,angle_gate_active=rank<DIMENSION_GATE,acceptance=acceptance,
              common_pair_fraction=float(finite.mean()),pca_scales='24,48,96',
              tangent_projection='direct PCA projector',**metadata)
    return [info|dict(method=m,
        nrmse=float(100*np.linalg.norm(paths[m][finite]-truth[finite])/normalizer),
        signed_bias=float(100*np.sum(paths[m][finite]-truth[finite])/signed_normalizer),
        connectivity=float(np.isfinite(paths[m]).mean()),components=int(components[m]),
        edges=int(mask.sum()),added=int(mask.sum()-masks[0].sum()))
        for m,mask in zip(METHODS,masks)]
