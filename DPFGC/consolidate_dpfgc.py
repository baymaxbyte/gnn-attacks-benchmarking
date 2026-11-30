#!/usr/bin/env python3
"""Consolidate DP-FGC across BOTH boxes (consistent 3-layer/64 vs He-faithful
2-layer/16), all ratios, and the epsilon sweep. Joins utility + leakage and splits
the two leakage channels:
  posterior channel = max over Attack-0..4  (released posteriors only)
  feature channel   = max over Attack-5..7  (raw node features + reference g)

Reads results/dpfgc_utility.csv and results/attacks/{dpfgc,dpfgche}_attack_auc.csv.
Writes results/dpfgc_consolidated.csv and prints a per-box summary."""
import csv, os, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ATT = os.path.join(RES, "attacks")
UTIL = os.path.join(RES, "dpfgc_utility.csv")
TAG_BOX = {"dpfgc": "consistent(3L/64)", "dpfgche": "he(2L/16)"}

POST = {f"Attack-{i}" for i in range(5)}
FEAT = {f"Attack-{i}" for i in (5, 6, 7)}

# utility: (box_tag, dataset, setting) -> row
util = {}
if os.path.exists(UTIL):
    for r in csv.DictReader(open(UTIL)):
        tag = "dpfgc" if r["box"] == "consistent" else "dpfgche"
        util[(tag, r["dataset"], f"r{r['ratio']}_e{r['eps1']}")] = r

rows = []
for tag in ("dpfgc", "dpfgche"):
    p = os.path.join(ATT, f"{tag}_attack_auc.csv")
    if not os.path.exists(p):
        continue
    A = collections.defaultdict(dict)
    for r in csv.DictReader(open(p)):
        A[(r["dataset"], r["ratio_eps"])][r["attack"]] = float(r["auc"])
    for (ds, s), d in A.items():
        post = max(d[a] for a in POST if a in d)
        feat = max(d[a] for a in FEAT if a in d)
        u = util.get((tag, ds, s), {})
        ratio = s.split("_e")[0][1:]; eps = s.split("_e")[1]
        rows.append(dict(box=TAG_BOX[tag], dataset=ds, ratio=ratio, eps=eps,
                         eps_total=u.get("eps_total", "?"),
                         acc=float(u.get("test_acc", 0)) if u else 0.0,
                         A0=d.get("Attack-0"), A6=d.get("Attack-6"),
                         post=post, feat=feat, lp=d.get("link_pred")))

out = os.path.join(RES, "dpfgc_consolidated.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["box", "dataset", "ratio", "eps_per_mech", "eps_total", "box_acc",
                "A0", "A6", "posterior_channel_max", "feature_channel_max", "link_pred"])
    for r in rows:
        w.writerow([r["box"], r["dataset"], r["ratio"], r["eps"], r["eps_total"],
                    f"{r['acc']:.4f}", f"{r['A0']:.3f}", f"{r['A6']:.3f}",
                    f"{r['post']:.3f}", f"{r['feat']:.3f}", f"{r['lp']:.3f}"])
print(f"wrote {out} ({len(rows)} rows)\n")

def eps_sort(e):
    return float("inf") if e == "inf" else float(e)

for tag in ("dpfgc", "dpfgche"):
    box = TAG_BOX[tag]
    br = [r for r in rows if r["box"] == box]
    if not br:
        continue
    print(f"=== {box} ===")
    print(f"{'ds':9} {'ratio':6} {'eps':4} {'acc%':>5} {'A0':>5} {'post*':>6} {'A6':>5} {'feat*':>6} {'lp':>5}")
    for ds in ("cora", "citeseer"):
        for ratio in ("0.3", "0.1", "0.05"):
            sub = sorted([r for r in br if r["dataset"] == ds and r["ratio"] == ratio],
                         key=lambda r: -eps_sort(r["eps"]))
            for r in sub:
                print(f"{ds:9} {ratio:6} {r['eps']:>4} {r['acc']*100:5.1f} {r['A0']:5.3f} "
                      f"{r['post']:6.3f} {r['A6']:5.3f} {r['feat']:6.3f} {r['lp']:5.3f}")
        print()
print("post* = best posterior-only attack (A0-4); feat* = best feature+ref-g attack (A5-7).")
