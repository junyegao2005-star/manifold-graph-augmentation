"""The original four data generators, unchanged; no graph algorithm here."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.distance import pdist
DIMENSIONS={"swiss":2,"s_gap":2,"cap":6,"clifford":8}
AMBIENT=32

def data(family, n, seed):
    rng = np.random.default_rng(seed)
    dimension = DIMENSIONS[family]
    metadata = {}
    if family == "swiss":
        lo = rng.uniform(1.3, 1.6) * np.pi
        hi = rng.uniform(4.3, 4.8) * np.pi
        grid = np.linspace(lo, hi, 32001)
        arc = (grid * np.sqrt(1 + grid**2) + np.arcsinh(grid)) / 2
        arc = (arc-arc[0])/(arc[-1]-arc[0])
        t = rng.uniform(size=n)
        theta = np.interp(t,arc,grid)
        scale = 2 / ((hi*np.sqrt(1+hi**2)+np.arcsinh(hi))-(lo*np.sqrt(1+lo**2)+np.arcsinh(lo)))
        height = rng.uniform(0, rng.uniform(.15,.24), size=n)
        signal = np.column_stack((scale*theta*np.cos(theta), height, scale*theta*np.sin(theta)))
        z = np.column_stack((t,height))
        truth = lambda: pdist(z)
        preview = signal.copy()
    elif family == "s_gap":
        gap = rng.uniform(.035, .065)
        center = rng.uniform(.43,.57)
        lo, hi = center-gap/2, center+gap/2
        t = rng.uniform(0,1-gap,size=n)
        t = np.where(t < lo,t,t+gap)
        limit = rng.uniform(1.20,1.48)*np.pi
        theta = (2*t-1)*limit
        height = rng.uniform(0,rng.uniform(.22,.34),size=n)
        signal = np.column_stack((np.sin(theta)/(2*limit), height,
                                  np.sign(theta)*(np.cos(theta)-1)/(2*limit)))
        z = np.column_stack((t,height))
        truth = lambda: pdist(z)
        metadata["gap_width"] = float(gap)
        preview = signal.copy()
    elif family == "cap":
        cap_angle = rng.uniform(.92,1.18)
        radius = rng.uniform(.32,.42)
        grid = np.linspace(0,cap_angle,8193)
        cdf = cumulative_trapezoid(np.sin(grid)**(dimension-1),grid,initial=0)
        phi = np.interp(rng.uniform(size=n),cdf/cdf[-1],grid)
        direction = rng.normal(size=(n,dimension))
        direction /= np.linalg.norm(direction,axis=1,keepdims=True)
        unit = np.column_stack((direction*np.sin(phi)[:,None],np.cos(phi)))
        signal = radius*unit
        truth = lambda: (radius*np.arccos(np.clip(unit @ unit.T,-1,1)))[np.triu_indices(n,1)]
        metadata["cap_angle_rad"] = float(cap_angle)
        preview = signal[:,[0,1,-1]]
    else:
        angles = rng.uniform(0,2*np.pi,size=(n,dimension))
        radius = rng.uniform(.12,.18)
        signal = radius*np.column_stack((np.cos(angles),np.sin(angles)))
        def truth():
            a,b = np.triu_indices(n,1)
            diff = np.abs(angles[a]-angles[b])
            return np.linalg.norm(np.minimum(diff,2*np.pi-diff)*radius,axis=1)
        a0,a1 = angles[:,:2].T
        preview = np.column_stack(((1.8+.62*np.cos(a1))*np.cos(a0),
                                   (1.8+.62*np.cos(a1))*np.sin(a0),.62*np.sin(a1)))
        metadata["factor_radius"] = float(radius)
    embedding = np.linalg.qr(rng.normal(size=(AMBIENT,signal.shape[1])))[0]
    observed = signal @ embedding.T
    return observed, truth, preview, metadata
