#!/usr/bin/env python3
"""Run the DP-FGC experiment across boxes x ratios x epsilon, for cora + citeseer.

Two target black boxes:
  consistent : the project 3-layer/hidden-64 GCN (mcc_boxes.GCN)        -> stem dpfgc
  he         : the attack paper's faithful 2-layer/hidden-16 GCN        -> stem dpfgche
               (lsa/models.py: He et al., no bias, Kipf norm, lr 0.01, 100 epochs)

Both boxes use the identical DP-FGC pipeline and the identical coarse-train + lift
serve protocol; only the network differs, so any change in leakage is the box's
effect. eps1=eps2=eps per setting; eps=inf is the non-private control.

Phases (default: both):
  --build   build boxes, write results/dpfgc_utility.csv
  --attack  run LSA over the built boxes, one CSV per box tag

Usage:
  python3 run_dpfgc.py --box both --ratios 0.3 0.1 0.05 --eps inf 8 4 2 1
"""
import os, sys, csv, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
TEMP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TEMP, "GRID", "DP sparsification"))
sys.path.insert(0, HERE)
import dpfgc
import _lsa_common as L

RES = os.path.join(HERE, "results")
ATTRES = os.path.join(RES, "attacks")
UTIL_CSV = os.path.join(RES, "dpfgc_utility.csv")


def etag(e):
    return "inf" if e == float("inf") else f"{e}"


def parse_eps(tokens):
    return [float("inf") if t.lower() in ("inf", "control", "none") else float(t) for t in tokens]


def build(datasets, ratios, eps_list, delta, seed, boxes):
    os.makedirs(RES, exist_ok=True)
    rows = []
    for box in boxes:
        for ds in datasets:
            for ratio in ratios:
                for e in eps_list:
                    st = dpfgc.build_box(ds, ratio, e, e, delta=delta, seed=seed, box=box)
                    print(f"[{box:10s}] {ds} r={ratio} eps=({etag(e)},{etag(e)}) -> "
                          f"acc={st['test_acc']*100:.1f}%  R={st['R']} nonempty={st['nonempty']} "
                          f"coarse_edges={st['coarse_edges']} T={st['thresh']:.2f}", flush=True)
                    rows.append(st)
    with open(UTIL_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["box", "dataset", "ratio", "eps1", "eps2", "eps_total", "delta", "R",
                    "nonempty", "coarse_edges", "sigma1", "sigma2", "thresh", "test_acc", "best_val"])
        for st in rows:
            w.writerow([st["box"], st["dataset"], st["ratio"], etag(st["eps1"]), etag(st["eps2"]),
                        etag(st["eps_total"]), st["delta"], st["R"], st["nonempty"],
                        st["coarse_edges"], f"{st['sigma1']:.4f}", f"{st['sigma2']:.4f}",
                        f"{st['thresh']:.4f}", f"{st['test_acc']:.4f}", f"{st['best_val']:.4f}"])
    print(f"\nwrote {UTIL_CSV} ({len(rows)} rows)", flush=True)


def attack(datasets, ratios, eps_list, boxes):
    os.makedirs(ATTRES, exist_ok=True)
    settings = [f"r{ratio}_e{etag(e)}" for ratio in ratios for e in eps_list]
    dirs, ref_stem, max_pos = L.attack_config(datasets)
    for box in boxes:
        prefix = dpfgc.BOX_PREFIX[box]
        print(f"\n########## ATTACK box={box} (tag {prefix}) ##########", flush=True)
        L.run_leakage(method=prefix, settings=settings,
                      target_stem=lambda ds, s, p=prefix: f"{ds}_{p}_{s}",
                      ref_stem=ref_stem,
                      res_dir=ATTRES, runs=3, setting_col="ratio_eps", grid=False,
                      dirs=dirs, max_pos=max_pos)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    ap.add_argument("--ratios", nargs="+", type=float, default=[0.3, 0.1, 0.05])
    ap.add_argument("--eps", nargs="+", default=["inf", "8", "4", "2", "1"])
    ap.add_argument("--box", choices=["consistent", "he", "both"], default="both")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build", action="store_true", help="build boxes only")
    ap.add_argument("--attack", action="store_true", help="run attack only")
    a = ap.parse_args()
    eps_list = parse_eps(a.eps)
    boxes = ["consistent", "he"] if a.box == "both" else [a.box]
    do_build = a.build or not a.attack
    do_attack = a.attack or not a.build
    if do_build:
        build(a.datasets, a.ratios, eps_list, a.delta, a.seed, boxes)
    if do_attack:
        attack(a.datasets, a.ratios, eps_list, boxes)
