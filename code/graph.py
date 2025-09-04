import numpy as np, scipy.sparse as sp
import scipy.sparse.linalg as spla
from sklearn.neighbors import NearestNeighbors

def build_knn_edges(X, k=12, sigma=None, sigma_scale=1.0, normalized="sym"):
    """kNN graph -> edge list + degrees."""
    n = X.shape[0]
    dists, idxs = NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X)
    dists, idxs = dists[:,1:], idxs[:,1:]
    if sigma is None:
        sigma = max(float(np.median(dists)), 1e-6)
    sigma *= float(sigma_scale)
    rows = np.repeat(np.arange(n), k)
    cols = idxs.reshape(-1)
    w = np.exp(- (dists.reshape(-1)**2) / (sigma**2))
    W = sp.coo_matrix((w,(rows,cols)),shape=(n,n))
    W = 0.5*(W+W.T)
    d = np.asarray(W.sum(axis=1)).ravel().astype(np.float32)
    coo = W.tocoo()
    return coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data.astype(np.float32), d, n, normalized

def laplacian_eigenmaps(rows, cols, w, n, d_out=2, normalized="sym"):
    """Compute spectral embedding with SciPy (CPU)."""
    W = sp.coo_matrix((w,(rows,cols)),shape=(n,n)).tocsr()
    d = np.asarray(W.sum(axis=1)).ravel()
    D = sp.diags(d)
    if normalized=="sym":
        D_inv_sqrt = sp.diags(1.0/np.sqrt(np.clip(d,1e-8,None)))
        L = sp.eye(n)-D_inv_sqrt@W@D_inv_sqrt
    else:
        L = D-W
    evals,evecs = spla.eigsh(L,k=d_out+1,which="SM")
    order = np.argsort(evals)
    evecs = evecs[:,order]
    return evecs[:,1:d_out+1].astype(np.float32)