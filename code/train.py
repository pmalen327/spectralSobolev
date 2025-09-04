# train.py
import argparse
import itertools
import csv
import os
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from data import load_swiss, load_scurve, load_torus, load_sphere_cap
from model import MLP
from graph import build_knn_edges, laplacian_eigenmaps

# Prefer CUDA if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- Utilities ----------
def _parse_list(s, cast=float):
    """Parse a comma-separated list string into a list with type cast."""
    vals = [v.strip() for v in str(s).split(",") if v.strip() != ""]
    return [cast(v) for v in vals]


# ---------- Procrustes alignment ----------
def procrustes_R(Yp, Yt, w=None):
    """Weighted (D) orthogonal Procrustes to align Yp to Yt."""
    if w is None:
        M = Yp.T @ Yt
    else:
        sw = torch.sqrt(torch.clamp(w, min=1e-8)).unsqueeze(1)
        M = (sw * Yp).T @ (sw * Yt)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return U @ Vh


# ---------- Laplacian apply via edge list ----------
def laplacian_apply(Z, rows, cols, w, deg, norm="sym"):
    """Apply L (sym or unnormalized) to features Z using only edges."""
    if norm == "sym":
        di, dj = deg[rows], deg[cols]
        scale = w / torch.sqrt(torch.clamp(di * dj, min=1e-8))
        S = torch.zeros_like(Z)
        S.index_add_(0, rows, scale.unsqueeze(1) * Z[cols])
        return Z - S
    else:
        S = torch.zeros_like(Z)
        S.index_add_(0, rows, w.unsqueeze(1) * Z[cols])
        return deg.unsqueeze(1) * Z - S


# ---------- Orthonormality penalty ----------
def ortho_penalty(Y, deg):
    """Encourage D-orthonormal columns and remove constant mode."""
    Dh = torch.sqrt(torch.clamp(deg, min=1e-8)).unsqueeze(1)
    YtDY = (Dh * Y).T @ (Dh * Y)
    I = torch.eye(Y.shape[1], device=Y.device, dtype=Y.dtype)
    p1 = torch.sum((YtDY - I) ** 2)
    ones = torch.ones((Y.shape[0], 1), device=Y.device, dtype=Y.dtype)
    p2 = torch.sum(((Dh * Y).T @ (Dh * ones)) ** 2)
    return p1 + p2


# ---------- Losses ----------
def _masked_mean_rows(Z, mask):
    if mask is None:
        return torch.mean(torch.sum(Z ** 2, dim=1))
    return torch.mean(torch.sum(Z[mask] ** 2, dim=1))


def mse_only_loss(Yp, Yt, deg, ortho_mu=0.0, mask=None):
    R = procrustes_R(Yp, Yt, deg)
    Z = Yp @ R - Yt
    mse = _masked_mean_rows(Z, mask)
    loss = mse + ortho_mu * ortho_penalty(Yp @ R, deg)
    return loss, {"R": R, "mse": float(mse)}


def sobolev_loss(Yp, Yt, rows, cols, w, deg, lam=1.0, norm="sym",
                 normalize_sobolev=False, ortho_mu=0.0, mask=None):
    R = procrustes_R(Yp, Yt, deg)
    Z = Yp @ R - Yt
    mse = _masked_mean_rows(Z, mask)
    LZ = laplacian_apply(Z, rows, cols, w, deg, norm)
    if mask is None:
        sob = torch.mean(torch.sum(LZ ** 2, dim=1))
    else:
        sob = torch.mean(torch.sum(LZ[mask] ** 2, dim=1))
    if normalize_sobolev:
        sob = sob / (torch.clamp(deg.mean(), min=1e-8))
    loss = mse + lam * sob + ortho_mu * ortho_penalty(Yp @ R, deg)
    return loss, {"R": R, "mse": float(mse), "sob": float(sob)}


# ---------- Training loop for one model ----------
def train_one_impl(loss_type, X, F, rows, cols, w, deg, norm,
                   epochs=400, lam=1.0, width=128, depth=3, act="relu",
                   lr=1e-3, weight_decay=0.0, log_every=50,
                   normalize_sobolev=False, ortho_mu=0.0,
                   lambda_schedule="none", mask=None):
    model = MLP(in_dim=X.shape[1], out_dim=F.shape[1],
                width=width, depth=depth, act=act).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    lam_curr = float(lam)
    for epoch in range(1, epochs + 1):
        # simple schedules
        if lambda_schedule == "warm" and epoch == 1:
            lam_curr = 0.5 * lam
        if lambda_schedule == "warm" and epoch == 101:
            lam_curr = lam
        if lambda_schedule == "anneal" and epoch in (101, 201, 301):
            lam_curr = max(lam_curr * 0.5, 1e-6)

        opt.zero_grad(set_to_none=True)
        Yp = model(X)

        if loss_type == "mse":
            loss, parts = mse_only_loss(Yp, F, deg, ortho_mu=ortho_mu, mask=mask)
        else:
            loss, parts = sobolev_loss(Yp, F, rows, cols, w, deg, lam=lam_curr, norm=norm,
                                       normalize_sobolev=normalize_sobolev, ortho_mu=ortho_mu, mask=mask)
        loss.backward()
        opt.step()

        if epoch % log_every == 0 or epoch == 1:
            extra = ""
            if loss_type == "sobolev":
                extra = f" sob={parts['sob']:.3e} λ={lam_curr:g}"
            print(f"[{loss_type:7s} {epoch:04d}] loss={loss.item():.4e} mse={parts['mse']:.3e}{extra}")

    with torch.no_grad():
        Yp = model(X)
        R = procrustes_R(Yp, F, deg)
        Z = (Yp @ R).detach().cpu().numpy()
    return model, Z


# ---------- kNN overlap ----------
def knn_overlap_cpu(X_ref_np, Y_embed_np, k=10):
    from sklearn.neighbors import NearestNeighbors
    nn_ref = NearestNeighbors(n_neighbors=k + 1).fit(X_ref_np)
    nn_emb = NearestNeighbors(n_neighbors=k + 1).fit(Y_embed_np)
    Iref = nn_ref.kneighbors(return_distance=False)[:, 1:]
    Iemb = nn_emb.kneighbors(return_distance=False)[:, 1:]
    inter = [len(set(Iref[i]).intersection(Iemb[i])) for i in range(len(X_ref_np))]
    return float(np.mean(inter)) / k


# ---------- Main run ----------
def run(n=2000, k=12, sigma_scale=1.0, epochs=400, lam=1.0,
        lambda_schedule="none", loss="both", width=128, depth=3, act="relu",
        lr=1e-3, weight_decay=0.0, normalize_sobolev=False, ortho_mu=0.0,
        dataset="swiss", target_noise=0.0, drop_edge_p=0.0, train_frac=1.0,
        plot=True, save_path=None, **unused):
    """Single experiment run. Returns dict of metrics."""
    # --- load data per dataset ---
    if dataset == "swiss":
        X_np, t_np = load_swiss(n=n, noise=0.0)
    elif dataset == "scurve":
        X_np, t_np = load_scurve(n=n, noise=0.0, nonuniform=False)
    elif dataset == "scurve_nonuniform":
        X_np, t_np = load_scurve(n=n, noise=0.0, nonuniform=True)
    elif dataset == "torus":
        X_np, t_np = load_torus(n=n, noise=0.01)
    elif dataset == "sphere_cap":
        X_np, t_np = load_sphere_cap(n=n, R=1.0, cap=0.8, noise=0.005)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # --- graph + eigenmaps (CPU) ---
    rows_np, cols_np, w_np, deg_np, n_nodes, norm = build_knn_edges(
        X_np, k=k, sigma_scale=sigma_scale
    )
    # optional: edge dropout to stress robustness
    if drop_edge_p > 0.0:
        rng = np.random.default_rng(0)
        keep = rng.random(w_np.shape[0]) > float(drop_edge_p)
        rows_np, cols_np, w_np = rows_np[keep], cols_np[keep], w_np[keep]

    F_np = laplacian_eigenmaps(rows_np, cols_np, w_np, n_nodes, d_out=2, normalized=norm)

    # add optional noise to target
    if target_noise > 0.0:
        rng = np.random.default_rng(0)
        F_np = F_np + float(target_noise) * rng.standard_normal(F_np.shape).astype(np.float32)

    # standardize target columns
    F_np = (F_np - F_np.mean(axis=0, keepdims=True)) / (F_np.std(axis=0, keepdims=True) + 1e-8)

    # tensors to device
    X = torch.from_numpy(X_np).to(device)
    F = torch.from_numpy(F_np).to(device)
    rows = torch.from_numpy(rows_np).to(device)
    cols = torch.from_numpy(cols_np).to(device)
    w = torch.from_numpy(w_np).to(device)
    deg = torch.from_numpy(deg_np).to(device)

    # optional: train subset mask
    if train_frac < 1.0:
        n_tot = X.shape[0]
        perm = torch.randperm(n_tot, device=device)
        ntr = max(1, int(train_frac * n_tot))
        train_idx = perm[:ntr]
        mask = torch.zeros(n_tot, dtype=torch.bool, device=device)
        mask[train_idx] = True
    else:
        mask = None

    # train one or both
    def _train(tag):
        return train_one_impl(tag, X, F, rows, cols, w, deg, norm,
                              epochs=epochs, lam=lam, width=width, depth=depth, act=act,
                              lr=lr, weight_decay=weight_decay, log_every=50,
                              normalize_sobolev=normalize_sobolev, ortho_mu=ortho_mu,
                              lambda_schedule=lambda_schedule, mask=mask)

    if loss in ("mse", "sobolev"):
        _, Z = _train(loss)
        Zs = {loss: Z}
    else:
        _, Z_mse = _train("mse")
        _, Z_sob = _train("sobolev")
        Zs = {"mse": Z_mse, "sobolev": Z_sob}

    # metrics
    scores = {}
    for tag, Z in Zs.items():
        scores[f"knn_{tag}"] = knn_overlap_cpu(X_np, Z, k=min(10, k))

    # plots
    if plot:
        if loss == "both":
            fig, axs = plt.subplots(1, 4, figsize=(18, 4))
        else:
            fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        axs = np.atleast_1d(axs)
        axs[0].scatter(X_np[:, 0], X_np[:, 2], c=t_np, s=3, cmap="viridis"); axs[0].set_title(f"{dataset} (x vs z)")
        axs[1].scatter(F_np[:, 0], F_np[:, 1], c=t_np, s=3, cmap="viridis"); axs[1].set_title("Spectral target")
        if loss == "both":
            axs[2].scatter(Zs["mse"][:, 0], Zs["mse"][:, 1], c=t_np, s=3, cmap="viridis"); axs[2].set_title("Learned (MSE)")
            axs[3].scatter(Zs["sobolev"][:, 0], Zs["sobolev"][:, 1], c=t_np, s=3, cmap="viridis"); axs[3].set_title("Learned (Sobolev)")
        else:
            axs[2].scatter(Zs[loss][:, 0], Zs[loss][:, 1], c=t_np, s=3, cmap="viridis"); axs[2].set_title(f"Learned ({loss})")
        for ax in axs:
            ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout()
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()

    return scores


# ---------- Grid search ----------
def grid_search(
    datasets, lams, ks, sigma_scales, widths, depths, acts,
    epochs, n, train_frac, target_noise, drop_edge_p,
    lr, weight_decay, normalize_sobolev, ortho_mu,
    loss, lambda_schedule, results_csv, plot_each=False, save_plots_dir=None
):
    os.makedirs(os.path.dirname(results_csv) or ".", exist_ok=True)
    header = ["dataset","lam","k","sigma_scale","width","depth","act","epochs","n",
              "train_frac","target_noise","drop_edge_p","lr","weight_decay",
              "normalize_sobolev","ortho_mu","loss","lambda_schedule",
              "knn_mse","knn_sobolev","ts"]
    if not os.path.exists(results_csv):
        with open(results_csv, "w", newline="") as f:
            csv.writer(f).writerow(header)

    if save_plots_dir:
        os.makedirs(save_plots_dir, exist_ok=True)

    for ds, lam, k, sig, w, d, act in itertools.product(
        datasets, lams, ks, sigma_scales, widths, depths, acts
    ):
        print(f"\n=== GRID RUN === dataset={ds} lam={lam} k={k} sigma={sig} width={w} depth={d} act={act} epochs={epochs} n={n}")
        fig_name = (f"{ds}_lam{lam:g}_k{k}_sig{sig:g}_w{w}_d{d}_{act}_ep{epochs}_n{n}.png").replace(".", "p")
        save_path = os.path.join(save_plots_dir, fig_name) if (plot_each and save_plots_dir) else None

        scores = run(
            n=n, k=k, sigma_scale=sig, epochs=epochs, lam=lam,
            lambda_schedule=lambda_schedule, loss=loss,
            width=w, depth=d, act=act, lr=lr, weight_decay=weight_decay,
            normalize_sobolev=normalize_sobolev, ortho_mu=ortho_mu,
            dataset=ds, target_noise=target_noise, drop_edge_p=drop_edge_p,
            train_frac=train_frac, plot=plot_each, save_path=save_path
        )
        row = [
            ds, lam, k, sig, w, d, act, epochs, n,
            train_frac, target_noise, drop_edge_p, lr, weight_decay,
            int(normalize_sobolev), ortho_mu, loss, lambda_schedule,
            scores.get("knn_mse",""), scores.get("knn_sobolev",""), int(time.time())
        ]
        with open(results_csv, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print("→ Scores:", scores)


# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()

    # core
    ap.add_argument("--dataset", type=str, default="swiss",
                    choices=["swiss","scurve","scurve_nonuniform","torus","sphere_cap"])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--sigma_scale", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--lambda_schedule", type=str, default="none", choices=["none","warm","anneal"])
    ap.add_argument("--loss", type=str, default="both", choices=["mse","sobolev","both"])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--act", type=str, default="relu", choices=["relu","silu","gelu"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--normalize_sobolev", action="store_true")
    ap.add_argument("--ortho_mu", type=float, default=0.0)
    ap.add_argument("--target_noise", type=float, default=0.0)
    ap.add_argument("--drop_edge_p", type=float, default=0.0)
    ap.add_argument("--train_frac", type=float, default=1.0)

    # single-run plotting
    ap.add_argument("--plot_each", action="store_true")
    ap.add_argument("--save_plot_path", type=str, default=None)

    # grid search
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--grid_datasets", type=str, default="swiss,scurve_nonuniform,torus")
    ap.add_argument("--grid_lams", type=str, default="0.1,1,3")
    ap.add_argument("--grid_ks", type=str, default="10,12,16")
    ap.add_argument("--grid_sigma_scales", type=str, default="0.5,1.0,2.0")
    ap.add_argument("--grid_widths", type=str, default="64,128")
    ap.add_argument("--grid_depths", type=str, default="2,3")
    ap.add_argument("--grid_acts", type=str, default="relu,silu")
    ap.add_argument("--grid_epochs", type=int, default=250)
    ap.add_argument("--grid_n", type=int, default=2000)
    ap.add_argument("--grid_plot_each", action="store_true")
    ap.add_argument("--save_plots_dir", type=str, default="plots")
    ap.add_argument("--results_csv", type=str, default="results.csv")

    args = ap.parse_args()

    if args.grid:
        # parse lists from CLI
        datasets = [s.strip() for s in args.grid_datasets.split(",") if s.strip() != ""]
        lams     = _parse_list(args.grid_lams, float)
        ks       = _parse_list(args.grid_ks, int)
        sigmas   = _parse_list(args.grid_sigma_scales, float)
        widths   = _parse_list(args.grid_widths, int)
        depths   = _parse_list(args.grid_depths, int)
        acts     = [s.strip() for s in args.grid_acts.split(",") if s.strip() != ""]

        grid_search(
            datasets=datasets, lams=lams, ks=ks, sigma_scales=sigmas,
            widths=widths, depths=depths, acts=acts,
            epochs=args.grid_epochs, n=args.grid_n,
            train_frac=args.train_frac, target_noise=args.target_noise, drop_edge_p=args.drop_edge_p,
            lr=args.lr, weight_decay=args.weight_decay,
            normalize_sobolev=args.normalize_sobolev, ortho_mu=args.ortho_mu,
            loss=args.loss, lambda_schedule=args.lambda_schedule,
            results_csv=args.results_csv, plot_each=args.grid_plot_each,
            save_plots_dir=args.save_plots_dir
        )
    else:
        # single run
        run(
            n=args.n, k=args.k, sigma_scale=args.sigma_scale, epochs=args.epochs, lam=args.lam,
            lambda_schedule=args.lambda_schedule, loss=args.loss,
            width=args.width, depth=args.depth, act=args.act,
            lr=args.lr, weight_decay=args.weight_decay,
            normalize_sobolev=args.normalize_sobolev, ortho_mu=args.ortho_mu,
            dataset=args.dataset, target_noise=args.target_noise, drop_edge_p=args.drop_edge_p,
            train_frac=args.train_frac, plot=args.plot_each, save_path=args.save_plot_path
        )


if __name__ == "__main__":
    main()
