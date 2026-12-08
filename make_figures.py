"""Paper figures from results/*.jsonl.  Usage: python make_figures.py  ->  figures/*.pdf, *.png"""
import json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

R = "results"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
DS = {"feats8": "Food-101 (accuracy)", "feats_imdb8": "MM-IMDb (F1-macro)"}
KEY = {"feats8": "f1_micro", "feats_imdb8": "f1_macro"}
C = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#6250d6", "#eda100"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MK = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "lines.linewidth": 1.8, "lines.markersize": 5,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def load(name):
    return [json.loads(l) for l in open(f"{R}/{name}.jsonl") if l.strip()]


def A(r, k, d=None):
    return r["args"].get(k, d)


def mean_std(vals):
    v = np.array(vals, float)
    return v.mean(), v.std()


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)
    print("saved", name)


def score(r, scen, feats):
    return 100 * r["results"][scen][KEY[feats]]


def group(runs, keyfn):
    g = collections.defaultdict(list)
    for r in runs:
        g[keyfn(r)].append(r)
    return g


def cfg_label(r):
    """Label for a communication configuration."""
    a = r["args"]
    parts = []
    if a.get("aggregation") == "aware": parts.append("aware")
    if a.get("participation", 1.0) < 1: parts.append(f"{int(a['participation']*100)}% clients")
    if a.get("local_epochs", 1) > 1: parts.append(f"{a['local_epochs']} epochs")
    if a.get("compress") == "int8": parts.append("int8")
    if a.get("compress") == "topk":
        parts.append(f"top-{a['topk']*100:g}%" + (" +EF" if a.get("error_feedback") else " no EF"))
    return " + ".join(parts) if parts else "FedAvg"


def is_types(r):
    return A(r, "shares") is not None


# ---------------------------------------------------------------- Fig 1: accuracy vs cumulative MB
def fig_comm_curves():
    runs = load("communication")
    want = ["FedAvg", "10% clients", "10 epochs", "int8", "top-10% +EF", "aware + 2 epochs + int8"]
    for setting, tag in ((False, "persample"), (True, "thirds")):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for ax, feats in zip(axes, DS):
            sel = [r for r in runs if A(r, "feats") == feats and is_types(r) == setting]
            g = group(sel, cfg_label)
            ci = 0
            for lab in want:
                if lab not in g: continue
                rs = g[lab]
                mb = np.array([h["round"] for h in rs[0]["history"]]) * rs[0]["bytes_per_round"] / 1e6
                ys = np.array([[100 * h["results"]["missing"][KEY[feats]] for h in r["history"]] for r in rs])
                ax.plot(mb, ys.mean(0), color=C[ci], label=lab)
                ax.fill_between(mb, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), color=C[ci], alpha=0.15, lw=0)
                ci += 1
            ax.set_xscale("log"); ax.set_title(DS[feats])
            ax.set_xlabel("cumulative traffic (MB, log)"); ax.set_ylabel("score on `missing` test set (%)")
            lo = 80 if feats == "feats8" else 40
            ax.set_ylim(lo, None)
        axes[0].legend(loc="lower right")
        save(fig, f"fig1_comm_curves_{tag}")


# ---------------------------------------------------------------- Fig 2: final score vs MB to target (Pareto)
def fig_pareto():
    runs = load("communication")
    for setting, tag in ((False, "persample"), (True, "thirds")):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        for ax, feats in zip(axes, DS):
            sel = [r for r in runs if A(r, "feats") == feats and is_types(r) == setting]
            g = group(sel, cfg_label)
            ref = g.get("FedAvg")
            if not ref: continue
            tgt = 0.98 * np.mean([r["results"]["missing"][KEY[feats]] for r in ref])
            pts = []
            for lab, rs in g.items():
                mbt = []
                for r in rs:
                    hit = [h["round"] for h in r["history"] if h["results"]["missing"][KEY[feats]] >= tgt]
                    if hit: mbt.append(hit[0] * r["bytes_per_round"] / 1e6)
                if len(mbt) < len(rs): continue
                pts.append((lab, np.mean(mbt), np.mean([score(r, "missing", feats) for r in rs])))
            for i, (lab, x, y) in enumerate(pts):
                col = C[0] if lab == "FedAvg" else MUTED
                ax.scatter(x, y, color=col, s=22, zorder=3)
            # Pareto frontier
            fr = sorted(pts, key=lambda p: p[1]); best = -1; line = []
            for p in fr:
                if p[2] > best: best = p[2]; line.append(p)
            ax.step([p[1] for p in line], [p[2] for p in line], where="post", color=C[1], lw=1.2)
            for lab, x, y in line + [q for q in pts if q[0] == "FedAvg"]:
                ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=5.5, color=INK)
            ax.set_xscale("log"); ax.set_title(DS[feats])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.margins(x=0.25)
            ax.set_xlabel("MB to reach 98% of FedAvg (log)"); ax.set_ylabel("final `missing` score (%)")
        save(fig, f"fig2_pareto_{tag}")


# ---------------------------------------------------------------- Fig 3: eta sweep
def fig_eta():
    runs = [r for r in load("paper") if A(r, "feats") == "feats8" and A(r, "missing") == "both"]
    g = group(runs, lambda r: A(r, "eta"))
    etas = sorted(g)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for i, sc in enumerate(["full", "text_only", "image_only", "missing"]):
        m = [mean_std([score(r, sc, "feats8") for r in g[e]]) for e in etas]
        ax.errorbar(etas, [x[0] for x in m], [x[1] for x in m], color=C[i], marker=MK[i], capsize=2, label=sc)
    ax.set_xlabel("missing rate η"); ax.set_ylabel("accuracy (%)"); ax.set_title("Food-101: effect of η")
    ax.legend(loc="lower left")
    save(fig, "fig3_eta_sweep")


# ---------------------------------------------------------------- Fig 4: share of full clients
def fig_shares():
    runs = [r for r in load("client_types") if A(r, "feats") == "feats8" and A(r, "method", "fedavg") == "fedavg"
            and A(r, "aggregation", "fedavg") == "fedavg"]
    g = defaultdict_share(runs)
    xs = sorted(g)
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    for i, sc in enumerate(["full", "text_only", "image_only"]):
        m = [mean_std([score(r, sc, "feats8") for r in g[x]]) for x in xs]
        ax.errorbar([100 * x for x in xs], [a for a, _ in m], [s for _, s in m], color=C[i], marker=MK[i], capsize=2, label=sc)
    ax.set_xlabel("share of full (two-modality) clients (%)"); ax.set_ylabel("accuracy (%)")
    ax.set_title("Food-101: client-type mix (FedAvg)"); ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig4_client_type_share")


def defaultdict_share(runs):
    g = collections.defaultdict(list)
    for r in runs:
        if A(r, "shares"):
            s = [float(v) for v in A(r, "shares").split(",")]
            g[s[2] / sum(s)].append(r)
    return g


# ---------------------------------------------------------------- Fig 5: number of clients
def fig_clients():
    runs = load("clients")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.8), gridspec_kw=dict(wspace=0.4))
    for j, feats in enumerate(DS):
        ax = axes[j]
        for i, eta in enumerate([0.0, 0.7]):
            g = group([r for r in runs if A(r, "feats") == feats and A(r, "eta") == eta and A(r, "method", "fedavg") == "fedavg"],
                      lambda r: A(r, "clients"))
            xs = sorted(g)
            m = [mean_std([score(r, "full", feats) for r in g[x]]) for x in xs]
            ax.errorbar(xs, [a for a, _ in m], [s for _, s in m], color=C[i], marker=MK[i], capsize=2, label=f"η={eta}")
        ax.set_xscale("log"); ax.set_xlabel("number of clients"); ax.set_ylabel("`full` score (%)"); ax.set_title(DS[feats])
        ax.legend(loc="lower left" if feats == "feats_imdb8" else "lower right")
    ax = axes[2]
    for i, feats in enumerate(DS):
        g = group([r for r in runs if A(r, "feats") == feats and A(r, "eta") == 0.7], lambda r: A(r, "clients"))
        xs = sorted(g)
        m = [mean_std([r["results"]["full"]["ece"] for r in g[x]]) for x in xs]
        ax.errorbar(xs, [a for a, _ in m], [s for _, s in m], color=C[i], marker=MK[i], capsize=2, label=DS[feats].split(" ")[0])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of clients"); ax.set_ylabel("raw ECE (`full`)")
    ax.set_title("Calibration vs clients"); ax.legend()
    save(fig, "fig5_clients")


# ---------------------------------------------------------------- Fig 6: baselines
def base_label(r):
    a = r["args"]
    m = a.get("method", "fedavg")
    if m == "fedmsplit": return "FedMSplit-style"
    if m == "mfedmc": return "MFedMC-style"
    if m == "local": return "Local only"
    if a.get("impute"): return "Imputation"
    if a.get("mu", 0) > 0: return f"FedProx μ={a['mu']:g}"
    if a.get("modality_dropout", 0) > 0: return "Modality dropout"
    if a.get("aggregation") == "aware": return "Aware avg"
    return "FedAvg"


def fig_baselines():
    runs = load("baselines")
    for setting, tag in ((False, "persample"), (True, "thirds")):
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw=dict(wspace=0.55))
        for ax, feats in zip(axes, DS):
            g = group([r for r in runs if A(r, "feats") == feats and is_types(r) == setting], base_label)
            labs = sorted(g, key=lambda l: -np.mean([score(r, "missing", feats) for r in g[l]]))
            y = np.arange(len(labs))
            for k, (sc, col) in enumerate((("full", C[0]), ("missing", C[1]))):
                m = [mean_std([score(r, sc, feats) for r in g[l]]) for l in labs]
                ax.errorbar([a for a, _ in m], y + (k - 0.5) * 0.25, xerr=[s for _, s in m], fmt=MK[k], color=col, ms=5,
                            elinewidth=0.9, capsize=2, label=sc)
            ax.set_yticks(y); ax.set_yticklabels(labs); ax.invert_yaxis()
            lo = min(np.mean([score(r, "missing", feats) for r in g[l]]) for l in labs)
            ax.set_title(DS[feats]); ax.set_xlabel("score (%)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
        save(fig, f"fig6_baselines_{tag}")


# ---------------------------------------------------------------- Fig 7: calibration
def fig_calibration():
    runs = [r for r in load("paper") if A(r, "missing") == "both" and A(r, "eta") == 0.7]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    scs = ["full", "text_only", "image_only", "missing"]
    for ax, feats in zip(axes, DS):
        rs = [r for r in runs if A(r, "feats") == feats]
        x = np.arange(len(scs))
        for k, (key, col, lab) in enumerate((("ece", C[1], "before"), ("ece_scaled", C[0], "after temperature scaling"))):
            m = [mean_std([r["results"][s][key] for r in rs]) for s in scs]
            ax.bar(x + (k - 0.5) * 0.38, [a for a, _ in m], 0.34, yerr=[s for _, s in m], color=col,
                   error_kw=dict(lw=0.8, capsize=1.5, ecolor=MUTED), label=lab)
        ax.set_xticks(x); ax.set_xticklabels(["full","text\nonly","image\nonly","missing"]); ax.set_ylabel("ECE"); ax.set_title(DS[feats]); ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left")
    save(fig, "fig7_calibration")

    # ECE vs eta (Food)
    runs = [r for r in load("paper") if A(r, "feats") == "feats8" and A(r, "missing") == "both"]
    g = group(runs, lambda r: A(r, "eta")); etas = sorted(g)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for k, (key, col, lab) in enumerate((("ece", C[1], "raw"), ("ece_scaled", C[0], "temperature-scaled"))):
        m = [mean_std([r["results"]["missing"][key] for r in g[e]]) for e in etas]
        ax.errorbar(etas, [a for a, _ in m], [s for _, s in m], color=col, marker=MK[k], capsize=2, label=lab)
    ax.set_xlabel("missing rate η"); ax.set_ylabel("ECE on `missing`"); ax.set_title("Food-101: ECE vs η"); ax.legend()
    save(fig, "fig7b_ece_vs_eta")


# ---------------------------------------------------------------- Fig 8: simulator vs Flower
def fig_parity():
    """Simulator vs Flower: only runs with identical settings (20 clients, IID, full participation, same rounds)."""
    def std_cfg(r):
        return (A(r, "clients", 20) == 20 and A(r, "alpha") is None and A(r, "participation", 1.0) == 1.0
                and A(r, "local_epochs", 1) == 1)
    def key(r): return (A(r, "feats"), A(r, "missing"), A(r, "eta"), A(r, "seed"), A(r, "rounds"))
    S = {key(r): r for r in load("paper") if std_cfg(r)}
    F = {}
    for r in load("flower"):
        if std_cfg(r) and key(r) in S: F[key(r)] = r      # the last run wins if a configuration was repeated
    pts = []
    for k, r in F.items():
        for sc in ("full", "image_only", "text_only", "missing"):
            pts.append((score(S[k], sc, k[0]), score(r, sc, k[0]), k[0]))
    print("parity pairs:", len(F), "runs,", len(pts), "points")
    for f in DS:
        d = np.array([b - a for a, b, ff in pts if ff == f])
        if len(d): print("  ", f, "n=%d mean diff %.2f, mean |diff| %.2f, max |diff| %.2f" % (len(d), d.mean(), np.abs(d).mean(), np.abs(d).max()))
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    for i, f in enumerate(DS):
        p = [(a, b) for a, b, ff in pts if ff == f]
        ax.scatter([a for a, _ in p], [b for _, b in p], color=C[i], s=14, marker=MK[i], label=DS[f].split(" ")[0], zorder=3)
    lo = min(min(a, b) for a, b, _ in pts) - 2; hi = max(max(a, b) for a, b, _ in pts) + 2
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("simulator score (%)"); ax.set_ylabel("Flower score (%)"); ax.set_title("Simulator vs Flower"); ax.legend(loc="upper left")
    save(fig, "fig8_sim_vs_flower")


# ---------------------------------------------------------------- Fig 9: error feedback
def fig_ef():
    runs = [r for r in load("communication") if not is_types(r) and A(r, "compress") in ("topk",) and A(r, "participation", 1.0) == 1.0
            and A(r, "local_epochs", 1) == 1 and A(r, "aggregation", "fedavg") == "fedavg"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, feats in zip(axes, DS):
        g = group([r for r in runs if A(r, "feats") == feats], lambda r: (A(r, "topk"), bool(A(r, "error_feedback"))))
        ks = sorted({k[0] for k in g}); x = np.arange(len(ks))
        for j, (ef, col, lab) in enumerate(((False, C[1], "no error feedback"), (True, C[0], "error feedback"))):
            m = [mean_std([score(r, "missing", feats) for r in g[(k, ef)]]) if (k, ef) in g else (np.nan, 0) for k in ks]
            ax.bar(x + (j - 0.5) * 0.38, [a for a, _ in m], 0.34, yerr=[s for _, s in m], color=col,
                   error_kw=dict(lw=0.8, capsize=1.5, ecolor=MUTED), label=lab)
        ax.set_xticks(x); ax.set_xticklabels([f"{k*100:g}%" for k in ks]); ax.set_xlabel("fraction of entries kept (top-k)")
        ax.set_ylabel("`missing` score (%)"); ax.set_title(DS[feats]); ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    save(fig, "fig9_error_feedback")


if __name__ == "__main__":
    for f in (fig_comm_curves, fig_pareto, fig_eta, fig_shares, fig_clients, fig_baselines, fig_calibration, fig_parity, fig_ef):
        try:
            f()
        except Exception as e:
            import traceback; print("FAILED", f.__name__); traceback.print_exc()
