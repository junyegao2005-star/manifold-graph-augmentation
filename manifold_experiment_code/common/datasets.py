"""The eight selected generators, preserving historical formulas and RNG calls."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import fresnel
from . import original_generators as graph

ORDER=['swiss','s_gap','cap','clifford','euler_spiral','s_curve','affine3','catenary_plane']
LABELS=['Swiss roll','S ribbon (gap)','Spherical cap','Clifford torus',
        'Euler spiral','S curve','Affine 3D','Catenary plane']
DIMS=[2,2,6,8,1,2,3,2]
graph.DIMENSIONS.update(dict(zip(ORDER,DIMS)))


def sample(family,n,seed):
    """Return clean R32 points, reference distances, and a color coordinate."""
    if family in ORDER[:4]:
        clean,metric,preview,metadata=graph.data(family,n,seed)
        return clean,metric(),preview[:,0],metadata|{'preview':preview}
    rng=np.random.default_rng(seed)
    if family=='euler_spiral':
        s=rng.uniform(0.0,2.0,n)
        fs,fc=fresnel(s*np.sqrt(2/np.pi))
        signal=np.column_stack((fc,fs))*np.sqrt(np.pi/2)
        truth=pdist(s[:,None]);color=s
    elif family=='s_curve':
        t=rng.uniform(-1.5*np.pi,1.5*np.pi,n)
        height=rng.uniform(0.0,2.0,n)
        signal=np.column_stack((np.sin(t),height,np.sign(t)*(np.cos(t)-1)))
        truth=pdist(np.column_stack((t,height)));color=t
    elif family=='affine3':
        p=4*rng.uniform(size=(n,3))
        A=np.array([[1.2,-.5,0],[.5,.9,0],[-.5,-.2,1],[.4,-.9,-.1],[1.1,-.3,0]])
        signal=p@A.T+np.array([3,-1,0,0,8])
        truth=pdist(signal);color=p[:,0]
    elif family=='catenary_plane':
        a=.1
        s=rng.uniform(-3.,3.,n);h=rng.uniform(0,1.4,n)
        signal=np.c_[a*np.arcsinh(s/a),h,np.hypot(a,s)-a]
        truth=pdist(np.c_[s,h]);color=s
    else:raise ValueError(family)
    # The historical generators used these respective calls. Preserve their RNG.
    embedding=np.linalg.qr(rng.normal(size=(32,3)) if family=='catenary_plane'
        else rng.standard_normal((32,signal.shape[1])))[0]
    return signal@embedding.T,truth,color,{'native_signal':signal}
