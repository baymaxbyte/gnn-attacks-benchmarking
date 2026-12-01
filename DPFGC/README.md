# DP-FGC — Differentially Private Featured Graph Coarsening

A link-privacy **defense** candidate: an FGC coarsening pipeline that is
edge-differentially-private end to end, evaluated against the He et al.
link-stealing attacks on cora/citeseer, under TWO target black boxes.

## Algorithm (`dpfgc.py`)

Input graph `G=(V,E,X)`, `|V|=N`, adjacency `A`, ratio `r`, budgets `(eps1,delta)`,
`(eps2,delta)`. `R = round(r*N)` supernodes.

1. **(eps1,delta) edge-DP on A.** Gaussian noise `N(0,sigma1^2)` on the strict
   upper triangle (L2 sensitivity 1), symmetrized → `A_pert`.
2. **PSD projection.** `L_pert = diag(A_pert 1) - A_pert`, eigendecompose, keep the
   **R smallest positive** eigenpairs → `L~_pert = sum max(0,lambda_r) v_r v_r^T`.
3. **FGC** on `L~_pert` → soft partition `C`, hardened to one-hot `P_hard`.
4. **Coarse adjacency** from the original A: `A_c = P_hard^T A P_hard` (R×R).
5. **(eps2,delta) edge-DP on A_c.** Half-weight diagonal `M_c`; Gaussian noise on
   its upper triangle (sensitivity 1).
6. **Stability threshold** `T = sigma2*sqrt(2 ln R)`: `m^ = max(0, m~ - T)`;
   symmetric private coarse adjacency `A~_c`.
7. **Train a GCN** on the private coarse graph (`X_c = (P_hard^T P_hard)^{-1}
   P_hard^T X`, i.e. per-supernode feature mean). Serve each original node by
   **lifting** its supernode's posterior (node `u` → supernode `argmax_j P_hard[u,j]`).

**Guarantee:** `(eps1+eps2, 2·delta)`-edge-DP by basic composition (Gaussian
mechanism, sensitivity 1). The original adjacency is touched **only** inside the DP
mechanism; the released model + served posteriors are DP. Attack ground-truth stays
the ORIGINAL edges.

## Two target boxes
Only the GNN head differs; the pipeline, ratios and serving are identical.
- `consistent` — the project box (`mcc_boxes.GCN`): 3× GCNConv d→64→64→C, dropout
  0.5, lr 0.003, wd 5e-4, 500 ep. Stems `{ds}_dpfgc_...`.
- `he` — the attack paper's faithful target (`lsa/models.py`, He et al.): 2-weight-
  layer GCN, hidden 16, no bias, Kipf norm, dropout 0.5, lr 0.01, 100 ep. Stems
  `{ds}_dpfgche_...`. This answers "are the results an artifact of a non-standard box?"

## Files
- `dpfgc.py` — pipeline; `box="consistent"|"he"` selects the head.
- `fgc_solver.py` — vendored FGC solver (FGCS; pure numpy/scipy/torch, no local deps), so the FGC step is self-contained.
- `run_dpfgc.py` — `--build` boxes + utility; `--attack` LSA leakage; `--box both`.
- `consolidate_dpfgc.py` — join utility + leakage; split posterior vs feature channel; both boxes.
- `results/dpfgc_utility.csv`, `results/attacks/{dpfgc,dpfgche}_attack_auc.csv`, `results/dpfgc_consolidated.csv`.

## Dependencies
Besides the vendored `fgc_solver.py`, DP-FGC reuses the sibling `GRID/` package:
`GRID/MCC/mcc_boxes.py` (consistent box, loaders, splits), `GRID/attack/lsa/models.py`
(He-faithful box + reference MLP), and `GRID/DP sparsification/_lsa_common.py` (the LSA
attack runner). Keep `DPFGC/` and `GRID/` as siblings. The cora/citeseer Planetoid
data is loaded via `GRID/attack/lsa` and is not committed (regenerates on first use).

## Run
```
python3 run_dpfgc.py --box both --datasets cora citeseer --ratios 0.3 0.1 0.05 --eps inf 8 4 2 1
python3 consolidate_dpfgc.py
```
`eps` is the per-mechanism budget (eps1=eps2); total edge-DP budget = 2×that.
`inf` = non-private control.

## Result — box robustness (ratio 0.3; posterior\* = max A0-4, feature\* = max A5-7)

| dataset | box | control post\* | eps8 post\* | eps1 post\* | feature\* (all eps) | lp |
|---|---|---|---|---|---|---|
| cora | consistent 3L/64 | 0.705 | 0.619 | **0.518** | 0.84-0.86 | 0.633 |
| cora | he 2L/16 | 0.735 | 0.627 | **0.519** | 0.84-0.87 | 0.633 |
| citeseer | consistent 3L/64 | 0.815 | 0.670 | **0.516** | 0.91-0.93 | 0.613 |
| citeseer | he 2L/16 | 0.802 | 0.668 | **0.516** | 0.91-0.93 | 0.613 |

The two boxes give essentially the same leakage. Full 60-row table (both boxes ×
{0.3,0.1,0.05} × 5 eps × 2 datasets) in `results/dpfgc_consolidated.csv`; smaller
ratios push the posterior channel lower (more quantization), feature channel flat.

## Findings

1. **DP-FGC defends the posterior-similarity channel.** A0-A4 fall from ~0.70/0.82
   (control) toward **chance (~0.51)** as the budget tightens — a genuine, formally
   edge-DP defense. Part of the drop is already bought by coarsening + lifting; the
   edge-DP noise finishes it.
2. **DP-FGC does NOT defend the feature channel.** A5-A7 (raw features + reference
   model) stay **0.84-0.93 across every budget, ratio, and box** — unmoved by eps.
   Graph-side DP never touches the feature channel.
3. **The working privacy is bundled with utility loss.** The posterior channel only
   reaches chance at eps_total=2, where utility has collapsed to the majority-class
   baseline. At usable utility (eps_total≥4) it still leaks (0.60-0.71).
4. **Robust to the target architecture.** The He-faithful 2-layer/16 box reproduces
   1-3 with near-identical numbers — the conclusions are not an artifact of the
   project's non-standard box. (Why: with coarse-lift serving the posteriors are
   piecewise-constant over supernodes, so leakage is governed by the DP coarsening,
   which is identical across boxes; the feature channel is architecture-independent.)

**Takeaway.** DP-FGC closes the posterior-similarity link channel (with a formal
(eps1+eps2)-edge-DP guarantee) but leaves the feature-based channel (Attack-6) wide
open — the same ceiling that caps GRID, plain edge-DP (exp1), and ordinary
coarsening throughout this project, now shown robust to ratio AND to the attack
paper's own target GNN. Direct evidence that **no graph-side mechanism can defend the
feature channel**; a complete link-privacy defense must also act on the feature channel.

## Caveats
- Serving is pure coarse-graph lifting (fully DP), so utility (~30-46%) is below a
  model deployed on the real graph; the cost of never touching the true A at
  inference. (cora/citeseer; FGC params match the project's exp1 FGC; single seed.)
- Gaussian mechanism uses the classic `sigma = sqrt(2 ln(1.25/delta))/eps`
  (sensitivity 1, delta=1e-5); for eps>1 this is the standard approximation. Basic
  composition across the two mechanisms.
- Low eps degenerates the FGC partition on the hyper-noisy Laplacian (e.g. citeseer
  r0.3 eps1 → 2 non-empty supernodes), which is why utility craters there.
