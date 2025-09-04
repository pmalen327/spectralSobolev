import numpy as np
from sklearn.datasets import make_swiss_roll, make_s_curve

def load_swiss(n=3000, noise=0.0, seed=0):
    X, t = make_swiss_roll(n, noise=noise, random_state=seed)
    return X.astype(np.float32), t.astype(np.float32)

def load_scurve(n=3000, noise=0.0, seed=0, nonuniform=False):
    X, t = make_s_curve(n, noise=noise, random_state=seed)
    if nonuniform:
        w = (np.sin(2*np.pi*(t - t.min())/(t.max()-t.min()))**2 + 0.1)
        keep = np.random.RandomState(seed).rand(n) < (w / w.max())
        X, t = X[keep], t[keep]
    return X.astype(np.float32), t.astype(np.float32)

def load_torus(n=3000, R=2.0, r=0.5, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 2*np.pi, n); v = rng.uniform(0, 2*np.pi, n)
    x = (R + r*np.cos(v)) * np.cos(u)
    y = (R + r*np.cos(v)) * np.sin(u)
    z = r * np.sin(v)
    X = np.stack([x, y, z], axis=1)
    if noise > 0: X += noise * rng.standard_normal(X.shape)
    t = u.astype(np.float32)  # simple color param
    return X.astype(np.float32), t

def load_sphere_cap(n=3000, R=1.0, cap=0.8, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n*2, 3)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    X = X[np.abs(X[:,2]) < cap][:n] * R
    if noise > 0: X += noise * rng.standard_normal(X.shape)
    t = X[:,2].copy()
    return X.astype(np.float32), t.astype(np.float32)