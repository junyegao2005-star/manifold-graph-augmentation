# Multiscale Tangent-Guided Graph Augmentation

Code for evaluating geodesic distance estimation on synthetic manifolds.

## Experiments

Eight manifold settings, with 12 clean point clouds each (six with 520 points and six with 960 points), embedded in R32. Gaussian noise levels: 0, 0.10, 0.25, and 0.50. The same noise draw is scaled across the three positive levels.

The four methods are 12-NN, 24-NN, matched shortest-edge augmentation, and the proposed method. Local PCA uses neighborhoods of 24, 48, and 96 points, with eigenvalue cutoff 0.30, squared projection-residual cutoff 0.40, and dimension cutoff 4.

NRMSE is evaluated on common reachable point pairs against clean reference geodesics. The full experiment comprises 384 observed clouds and 1,536 graph evaluations.

## Reproduction

Python 3.12. Run from the repository root:

```bash
python -m pip install -r requirements.txt
python run_all.py --workers 1
```
