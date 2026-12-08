"""SVD rank check on the real 10k matrix: power method vs scipy, and the elbow plot.

Run from the repo root: python -m notebooks.svd_rank_check
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from src.split import build_train, filter_rare_tracks, load_split
from src.svd_rec import TruncatedSVDRecommender

from notebooks.svd_experiments import poster_style

RANK = 64


def fit_and_time(A, method):
    """Fit the recommender with one SVD method and return it with the fit time."""
    model = TruncatedSVDRecommender(rank=RANK, method=method)
    start = time.perf_counter()
    model.fit(A)
    return model, time.perf_counter() - start


full = sp.load_npz("data/processed/playlists.npz")
print(f"Full matrix shape: {full.shape}, nnz: {full.nnz:,}")
del full

# Same training matrix the runs see: hidden validation songs removed, then rare songs dropped.
X = sp.load_npz("data/processed/playlists_10k.npz").tocsr()
split = load_split("data/processed/split_val.npz")
A, kept = filter_rare_tracks(build_train(X, split))
print(f"10k training matrix shape: {A.shape}, nnz: {A.nnz:,}, songs kept: {kept.sum():,}")

power, power_time = fit_and_time(A, "power")
scipy_svd, scipy_time = fit_and_time(A, "scipy")
print(f"Power method fit took {power_time:.2f} seconds")
print(f"scipy svds fit took {scipy_time:.2f} seconds")
print(f"scipy was {power_time / scipy_time:.1f} times faster")
print("Singular values match scipy:",
      np.allclose(power.singular_values, scipy_svd.singular_values, rtol=1e-2))

# M4D 7.2: ||A - A_k||_F^2 = sum_{j>k} sigma_j^2, so the top k keep sum_{j<=k} sigma_j^2.
# A is 0/1, so ||A||_F^2 is just the number of nonzeros.
s = power.singular_values
captured = np.cumsum(s ** 2) / A.nnz
for k in (16, 32, 64):
    print(f"Top {k} directions keep {captured[k - 1]:.3f} of ||A||_F^2")

# L11 elbow method: look for where adding another direction stops helping much.
poster_style()  # same fonts and line widths as the recall figures
plt.figure(figsize=(9, 6))
plt.plot(np.arange(1, RANK + 1), captured, color="#D55E00", marker="o", markersize=5)
plt.xlabel("number of SVD dimensions k")
plt.ylabel(r"fraction of $\|A\|_F^2$ kept by the top k")
plt.title("Elbow plot: real playlists (10,000, 0/1 matrix)")
plt.ylim(bottom=0)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/svd_elbow.png", dpi=200)
print("Saved figures/svd_elbow.png")
