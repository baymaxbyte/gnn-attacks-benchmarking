#!/usr/bin/env python3
"""DP-FGC: differentially private Featured Graph Coarsening.

Implements the IIT-Delhi notebook algorithm (steps 1-7): a graph-coarsening
pipeline that is edge-differentially-private end to end, built as a candidate
link-privacy *defense* for the link-stealing benchmark.

Pipeline (all operations on the N-node input graph G=(V,E,X), |V|=N):

  1. (eps1,delta1) edge-DP on the adjacency.
       A_upper = upper-triangle(A);  A~_upper = A_upper + Z1, (Z1)_ij ~ N(0,sigma1^2)
       A_pert  = A~_upper + A~_upper^T              (L2 sensitivity of A_upper = 1)
  2. PSD projection of the noisy Laplacian.
       L_pert = diag(A_pert 1) - A_pert   (may be indefinite due to noise)
       eigendecompose; keep the R SMALLEST POSITIVE eigenpairs:
       L~_pert = sum_{r in I_R} max(0, lambda_r) v_r v_r^T       (R = round(ratio*N))
  3. FGC on L~_pert -> soft partition C; harden to one-hot P_hard (argmax per row).
  4. Coarse adjacency from the ORIGINAL A:  A_c = P_hard^T A P_hard   (R x R).
  5. (eps2,delta2) edge-DP on the coarse adjacency.
       M_c = A_c off-diagonal, (1/2)A_c on the diagonal (each self-edge counted once);
       M~_c^upper = M_c^upper + Z2, (Z2)_ij ~ N(0,sigma2^2)   (sensitivity 1)
  6. Stability threshold T = sigma2*sqrt(2 ln R):
       m^_ij = max(0, m~_ij - T);  A~_c symmetric (2*m^_ii on the diagonal).
  7. Train a GNN on the private coarse graph:
       X_c = (P_hard^T P_hard)^{-1} P_hard^T X   (per-supernode feature mean)
       L~_c = diag(A~_c 1) - A~_c;  serve per original node by lifting the coarse
       posterior through P_hard (node u inherits supernode argmax_j P_hard[u,j]).

Total guarantee: (eps1+eps2, delta1+delta2)-edge-DP by basic composition
(Gaussian mechanism, sensitivity 1, homophilic-graph assumption per the notes).

Serving is on the DP coarse graph only -- the original adjacency A is touched
ONLY inside the DP mechanism (steps 1 and 4->5), so the released box + posteriors
are differentially private. Attack ground-truth stays the ORIGINAL edges.
"""
import os, sys, math
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
TEMP = os.path.dirname(HERE)                               # .../Benchmarking/temp
GRIDROOT = os.path.join(TEMP, "GRID")
BENCH = os.path.dirname(TEMP)                              # .../Benchmarking
MCC = os.path.join(GRIDROOT, "MCC")
sys.path.insert(0, MCC)
import mcc_boxes as M

import importlib.util
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
# Prefer the vendored copy (makes DPFGC/ self-contained for the FGC solver); fall
# back to the Benchmarking tree when running inside the full dev repo.
_fgc_local = os.path.join(HERE, "fgc_solver.py")
_fgc_path = _fgc_local if os.path.exists(_fgc_local) else os.path.join(BENCH, "FGC benchmarking", "fgc_solver.py")
FGC = _load("fgc_solver", _fgc_path)

# FGC hyperparameters: identical to the project's exp1 FGC box (comparability).
FGC_PARAMS = dict(lam=0.001, alpha=1.0, gamma=0.001, beta=0.001)
EIG_TOL = 1e-8          # eigenvalue > EIG_TOL counts as "positive"
HE_WD = 5e-4            # He et al. p8: weight decay 5e-4 (first layer only, via l2_reg)
torch.set_num_threads(4)


def _he_modules():
    """Lazily import the attack paper's faithful target GCN (lsa/models.py:
    2 weight layers, hidden 16, no bias, Kipf normalization) + its training
    utilities and hyperparameters (lr 0.01, 100 epochs, dropout 0.5)."""
    ap = os.path.join(GRIDROOT, "attack")
    if ap not in sys.path:
        sys.path.insert(0, ap)
    from lsa.models import GCN as HeGCN, masked_cross_entropy, l2_reg
    from lsa.spec import TARGET_HIDDEN, TARGET_DROPOUT, TARGET_LR, TARGET_EPOCHS
    return (HeGCN, masked_cross_entropy, l2_reg,
            TARGET_HIDDEN, TARGET_DROPOUT, TARGET_LR, TARGET_EPOCHS)


# --------------------------------------------------------------- DP primitives
def gaussian_sigma(eps, delta, sensitivity=1.0):
    """Classic Gaussian-mechanism noise std for (eps,delta)-DP at given L2
    sensitivity. eps=inf (or None) -> 0 (no-DP control)."""
    if eps is None or eps == float("inf"):
        return 0.0
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / eps


def _perturb_upper(n, base_upper_full, sigma, rng):
    """Add N(0,sigma^2) to the strict upper triangle (i<j) of an n x n matrix and
    symmetrize. base_upper_full is the full dense matrix; only i<j entries used."""
    iu = np.triu_indices(n, k=1)
    noisy = base_upper_full[iu] + (rng.normal(0.0, sigma, size=len(iu[0])) if sigma > 0 else 0.0)
    out = np.zeros((n, n), dtype=np.float64)
    out[iu] = noisy
    return out + out.T


# ------------------------------------------------------------------ steps 1-6
def dp_coarsen(A, X, labels, nclasses, ratio, eps1, eps2, delta=1e-5, seed=0):
    """Run DP-FGC steps 1-6; return the private coarse graph + assignment + stats."""
    rng = np.random.RandomState(seed)
    n = A.shape[0]
    R = max(2, int(round(ratio * n)))
    Ad = np.asarray(A.todense(), dtype=np.float64)

    # --- step 1: (eps1,delta1) edge-DP on A ---
    sigma1 = gaussian_sigma(eps1, delta)
    A_pert = _perturb_upper(n, Ad, sigma1, rng)          # symmetric, zero diagonal

    # --- step 2: perturbed Laplacian + PSD projection onto R smallest positive ---
    L_pert = np.diag(A_pert.sum(1)) - A_pert
    L_pert = 0.5 * (L_pert + L_pert.T)                   # enforce exact symmetry
    w, V = np.linalg.eigh(L_pert)                        # ascending eigenvalues
    pos = np.where(w > EIG_TOL)[0]                        # indices of positive eigenvalues
    take = pos[:R]                                        # R SMALLEST positive
    lam = np.clip(w[take], 0.0, None)
    Vr = V[:, take]
    L_tilde = (Vr * lam) @ Vr.T                           # sum max(0,lam) v v^T
    L_tilde = 0.5 * (L_tilde + L_tilde.T)

    # --- step 3: FGC on L~_pert -> soft C -> hard one-hot P ---
    C, _, _ = FGC.coarsen(L_tilde, X, R, **FGC_PARAMS)
    P = FGC.harden(C).numpy().astype(np.float64)          # N x R one-hot
    assign = P.argmax(1)
    sizes = P.sum(0)                                      # supernode sizes

    # --- step 4: coarse adjacency from ORIGINAL A ---
    A_c = P.T @ Ad @ P                                    # R x R, nonneg

    # --- step 5: privatize A_c (half-weight diagonal so self-edges count once) ---
    M_c = A_c.copy()
    np.fill_diagonal(M_c, 0.5 * np.diag(A_c))
    sigma2 = gaussian_sigma(eps2, delta)
    iu = np.triu_indices(R, k=1)                          # strict upper (off-diagonal)
    noisy_off = M_c[iu] + (rng.normal(0.0, sigma2, size=len(iu[0])) if sigma2 > 0 else 0.0)
    diag_noise = np.diag(M_c) + (rng.normal(0.0, sigma2, size=R) if sigma2 > 0 else 0.0)

    # --- step 6: stability threshold + symmetric A~_c (2*m^_ii on diagonal) ---
    T = sigma2 * math.sqrt(2.0 * math.log(max(R, 2))) if sigma2 > 0 else 0.0
    off_hat = np.maximum(0.0, noisy_off - T)
    diag_hat = np.maximum(0.0, diag_noise - T)
    A_tilde = np.zeros((R, R), dtype=np.float64)
    A_tilde[iu] = off_hat
    A_tilde = A_tilde + A_tilde.T
    np.fill_diagonal(A_tilde, 2.0 * diag_hat)

    stats = dict(R=R, sigma1=sigma1, sigma2=sigma2, thresh=T,
                 nonempty=int((sizes > 0).sum()),
                 max_size=int(sizes.max()), mean_size=float(sizes[sizes > 0].mean()),
                 coarse_edges=int((np.triu(A_tilde, 1) > 0).sum()),
                 coarse_adj_mass=float(np.triu(A_tilde, 1).sum()))
    return dict(P=P, assign=assign, sizes=sizes, A_tilde=A_tilde, stats=stats)


# ------------------------------------------------------------------ step 7
def _coarse_labels(assign, R, labels, train_mask, val_mask, nclasses):
    """Coarse node label = majority of TRAIN members (fallback: all members).
    keep_train = supernode has >=1 train member. Also returns per-supernode
    membership lists for lifting."""
    Yc = np.zeros(R, dtype=np.int64)
    keep = np.zeros(R, dtype=bool)
    for s in range(R):
        mem = np.where(assign == s)[0]
        if len(mem) == 0:
            continue
        trm = mem[train_mask[mem]]
        src = trm if len(trm) > 0 else mem
        v, cc = np.unique(labels[src], return_counts=True)
        Yc[s] = int(v[cc.argmax()]); keep[s] = len(trm) > 0
    return Yc, keep


def _train_he(coarse, X, labels, nclasses, train_mask, val_mask, test_mask, seed=0):
    """Same coarse-train + lift-serve protocol as the consistent box, but the
    network is the attack paper's faithful target (He et al.: 2-weight-layer GCN,
    hidden 16, no bias, Kipf normalization, lr 0.01, 100 epochs, l2 5e-4)."""
    import scipy.sparse as sp
    HeGCN, mce, l2reg, HID, DRO, LR, EP = _he_modules()
    P = coarse["P"]; assign = coarse["assign"]; A_tilde = coarse["A_tilde"]; sizes = coarse["sizes"]
    R = coarse["stats"]["R"]; d = X.shape[1]

    inv = np.where(sizes > 0, 1.0 / np.clip(sizes, 1, None), 0.0)
    Xc_t = torch.tensor((P.T @ X) * inv[:, None], dtype=torch.float32)
    # coarse adjacency (off-diagonal, weighted); GCN.preprocess re-adds I + normalizes
    adj_c = sp.csr_matrix(A_tilde * (1.0 - np.eye(R)))
    support = HeGCN.preprocess(adj_c)

    Yc, keep = _coarse_labels(assign, R, labels, train_mask, val_mask, nclasses)
    if not keep.any():
        keep = sizes > 0
    Yoh = torch.eye(nclasses)[torch.from_numpy(Yc)]
    keep_t = torch.from_numpy(keep)
    assign_t = torch.from_numpy(assign).long()
    yt = torch.from_numpy(labels); vmask = torch.from_numpy(val_mask)

    torch.manual_seed(seed)
    model = HeGCN(d, nclasses, hidden=HID, dropout=DRO, n_layers=2)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_post = -1.0, None
    for ep in range(EP):
        model.train(); opt.zero_grad()
        logits = model(Xc_t, support)
        (mce(logits, Yoh, keep_t) + l2reg(model, HE_WD)).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pc = torch.softmax(model(Xc_t, support), dim=1)
            post_N = pc[assign_t]
            va = float((post_N.argmax(1)[vmask] == yt[vmask]).float().mean())
        if va > best:
            best = va
            best_post = (post_N / post_N.sum(1, keepdim=True)).detach().numpy()
    acc = float((best_post.argmax(1)[test_mask] == labels[test_mask]).mean())
    return best_post, acc, best


def train_dp_box(coarse, X, labels, nclasses, train_mask, val_mask, test_mask,
                 seed=0, box="consistent"):
    """Train a GCN on the private coarse graph; serve each original node by lifting
    its supernode's posterior. Returns (post_N, acc_test, best_val).
    box="consistent" -> project 3-layer/hidden-64 box (mcc_boxes.GCN);
    box="he"         -> attack paper's faithful 2-layer/hidden-16 GCN."""
    if box == "he":
        return _train_he(coarse, X, labels, nclasses, train_mask, val_mask, test_mask, seed=seed)
    P = coarse["P"]; assign = coarse["assign"]; A_tilde = coarse["A_tilde"]
    R = coarse["stats"]["R"]; d = X.shape[1]

    # coarse features X_c = (P^T P)^{-1} P^T X  (one-hot P -> per-supernode mean)
    sizes = coarse["sizes"]; inv = np.where(sizes > 0, 1.0 / np.clip(sizes, 1, None), 0.0)
    Xc = (P.T @ X) * inv[:, None]
    Xc = torch.tensor(Xc, dtype=torch.float32)

    # coarse graph edges (off-diagonal of A~_c, weighted); GCNConv adds self-loops
    Ac = torch.tensor(A_tilde, dtype=torch.float32)
    Ac = Ac * (1.0 - torch.eye(R))
    ei = (Ac > 0).nonzero().t().long()
    ew = Ac[ei[0], ei[1]].float()

    Yc, keep = _coarse_labels(assign, R, labels, train_mask, val_mask, nclasses)
    if not keep.any():
        keep = sizes > 0
    Yc_t = torch.from_numpy(Yc); keep_t = torch.from_numpy(keep)
    assign_t = torch.from_numpy(assign).long()
    yt = torch.from_numpy(labels)
    vmask = torch.from_numpy(val_mask); tmask = torch.from_numpy(test_mask)

    torch.manual_seed(seed); model = M.GCN(d, nclasses)
    opt = torch.optim.Adam(model.parameters(), lr=M.LR, weight_decay=M.WD)
    best, best_post = -1.0, None
    for ep in range(M.EPOCHS):
        model.train(); opt.zero_grad()
        out = model(Xc, ei, ew)
        Fn.nll_loss(out[keep_t], Yc_t[keep_t]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pc = model(Xc, ei, ew).exp()                 # R x C coarse posteriors
            post_N = pc[assign_t]                         # lift to N nodes
            va = float((post_N.argmax(1)[vmask] == yt[vmask]).float().mean())
        if va > best:
            best = va
            best_post = (post_N / post_N.sum(1, keepdim=True)).detach().numpy()
    acc = float((best_post.argmax(1)[test_mask] == labels[test_mask]).mean())
    return best_post, acc, best


# ------------------------------------------------------------------ driver
BOX_PREFIX = {"consistent": "dpfgc", "he": "dpfgche"}


def build_box(ds, ratio, eps1, eps2, delta=1e-5, seed=0, save_stem=None, box="consistent"):
    """Full DP-FGC box for one (dataset, ratio, eps1, eps2, box). Saves posteriors to
    attack/data/pred/<save_stem>_pred.pkl. Default stem {ds}_{prefix}_r{ratio}_e{eps}
    with prefix dpfgc (consistent 3-layer box) or dpfgche (He-faithful 2-layer box).
    Returns a stats dict including held-out test accuracy."""
    A, X, labels, Cn = M.load_any(ds)
    mtr, mva, mte = M.split_6020(labels, Cn)
    coarse = dp_coarsen(A, X, labels, Cn, ratio, eps1, eps2, delta=delta, seed=seed)
    post, acc, bv = train_dp_box(coarse, X, labels, Cn, mtr, mva, mte, seed=seed, box=box)
    st = coarse["stats"]
    if save_stem is None:
        etag = "inf" if eps1 == float("inf") else f"{eps1}"
        save_stem = f"{ds}_{BOX_PREFIX[box]}_r{ratio}_e{etag}"
    M.save(save_stem, post)
    st.update(box=box, dataset=ds, ratio=ratio, eps1=eps1, eps2=eps2, delta=delta,
              eps_total=(float("inf") if eps1 == float("inf") else eps1 + eps2),
              test_acc=acc, best_val=bv, stem=save_stem)
    return st
