"""Minimum working example for the pair-kernel ensemble (PKE).

Generates a tiny synthetic Perturb-seq-like screen, fits the shipped PKE model,
predicts held-out interaction residuals, and prints the gene-level versus
pair-specific decomposition together with posterior-variance uncertainty.

Run from the repository root:
    python examples/mwe.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "pke"))

import fmcore as F  # noqa: E402
from fm_bio import PKE  # noqa: E402
from fm_rev import post_var  # noqa: E402

SEED = 0
N_GENES = 10
N_READOUT = 36
N_CELLS = 16
# G10 is measured as a single and in only two training doubles, so its
# held-out pairs carry higher posterior variance than pairs of frequent genes.
HOLD_OUT = [("G01", "G02"), ("G04", "G08"), ("G03", "G10"), ("G09", "G10")]
G10_TRAIN = {("G01", "G10"), ("G02", "G10")}


def _pair_label(a, b):
    return f"{a}_{b}"


def synthesize(rng):
    """Tiny Perturb-seq-like screen: control, singles, and doubles."""
    genes = [f"G{i:02d}" for i in range(1, N_GENES + 1)]
    readout = [f"R{i:02d}" for i in range(1, N_READOUT + 1)]
    raw = {}
    for i, g in enumerate(genes):
        v = rng.normal(size=N_READOUT)
        v[(3 * i) % N_READOUT] += 2.2
        v[(3 * i + 1) % N_READOUT] += 1.1
        raw[g] = v
    ctrl = 1.2 + 0.05 * rng.normal(size=N_READOUT)

    # Interaction residuals are a smooth function of the single-perturbation
    # geometry: the same gene kernels that PKE builds from the singles.
    probe = PKE(raw, genes)
    pairs = [(genes[i], genes[j]) for i in range(N_GENES) for j in range(i + 1, N_GENES)]
    Ks, Kp = probe.kparts(probe.idx(pairs), probe.idx(pairs))
    Wm = np.zeros((4, N_READOUT))
    Wp = np.zeros((4, N_READOUT))
    Wm[:, : N_READOUT // 2] = rng.normal(size=(4, N_READOUT // 2))
    Wp[:, N_READOUT // 2 :] = rng.normal(size=(4, N_READOUT // 2))
    pair_scale = np.array([0.6 + 1.6 * ((i % 5) / 4) for i in range(len(pairs))])[:, None]
    Y = (
        0.25
        + (Ks @ rng.normal(size=(len(pairs), 4))) @ Wm
        + pair_scale * (Kp @ rng.normal(size=(len(pairs), 4))) @ Wp
    )

    means = {"control": ctrl}
    for g in genes:
        means[g] = ctrl + raw[g]
    for i, (a, b) in enumerate(pairs):
        means[_pair_label(a, b)] = ctrl + raw[a] + raw[b] + Y[i]

    rows, labels = [], []
    for cond, mu in means.items():
        rows.append(mu + 0.06 * rng.normal(size=(N_CELLS, N_READOUT)))
        labels.extend([cond] * N_CELLS)
    X = np.clip(np.vstack(rows), 0.0, None)
    return X, np.asarray(labels), readout, genes, pairs


def pseudobulk(X, labels):
    conds = sorted(set(labels.tolist()), key=lambda c: (c != "control", c))
    return conds, {c: X[labels == c].mean(0) for c in conds}


def r2_score(true, pred, baseline):
    denom = float(np.sum((true - baseline) ** 2))
    return 1.0 - float(np.sum((true - pred) ** 2)) / max(denom, 1e-12)


def maybe_plot(path, true_norm, pred_norm, names, main_norm, pair_norm, post):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping the figure.", flush=True)
        return None
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.6))
    ax[0].scatter(true_norm, pred_norm, c="#2a78d6", s=40, zorder=3)
    lo = 0.0
    hi = max(float(np.max(true_norm)), float(np.max(pred_norm))) * 1.08
    ax[0].plot([lo, hi], [lo, hi], color="#a3a29c", lw=1, ls="--")
    for x, y, name in zip(true_norm, pred_norm, names):
        ax[0].annotate(name, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7)
    ax[0].set_xlabel("Observed residual norm")
    ax[0].set_ylabel("PKE predicted residual norm")
    ax[0].set_title("Held-out doubles")
    idx = np.arange(len(names))
    ax[1].bar(idx - 0.18, main_norm, width=0.36, color="#1baf7a", label="gene-level")
    ax[1].bar(idx + 0.18, pair_norm, width=0.36, color="#eb6834", label="pair-specific")
    ax[1].set_xticks(idx)
    ax[1].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax[1].set_ylabel("Norm of predicted part")
    ax[1].set_title("ANOVA split of held-out predictions")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def is_train_pair(pair):
    if pair in HOLD_OUT or tuple(reversed(pair)) in HOLD_OUT:
        return False
    if "G10" in pair and pair not in G10_TRAIN and tuple(reversed(pair)) not in G10_TRAIN:
        return False
    return True


def main():
    rng = np.random.default_rng(SEED)
    X, labels, readout, genes, _ = synthesize(rng)
    conds, expr = pseudobulk(X, labels)
    singles, parsed, dropped = F.parse_conditions(conds)
    if dropped:
        raise SystemExit(f"unexpected dropped conditions: {dropped}")
    R = np.asarray(F.residual_exact(expr, "control", parsed), dtype=np.float64)
    raw = {s: expr[s] - expr["control"] for s in singles}
    pairs = [(a, b) for _, a, b in parsed]
    hold = {frozenset(p) for p in HOLD_OUT}
    train_idx = [i for i, p in enumerate(pairs) if is_train_pair(p)]
    test_idx = [i for i, p in enumerate(pairs) if frozenset(p) in hold]
    train_pairs = [pairs[i] for i in train_idx]
    test_pairs = [pairs[i] for i in test_idx]

    model = PKE(raw, singles).fit(train_pairs, R[train_idx])
    pred, main, pair, _ = model.predict(test_pairs, parts=True)
    var = post_var(model, test_pairs)
    true = R[test_idx]
    additive = np.zeros_like(true)
    intercept = np.repeat(model.mu[None, :], len(test_pairs), axis=0)

    print("PKE minimum working example", flush=True)
    print(
        f"cells={X.shape[0]} readout_genes={X.shape[1]} singles={len(singles)} "
        f"doubles={len(pairs)} train={len(train_pairs)} held_out={len(test_pairs)}",
        flush=True,
    )
    print(
        f"fitted kernels={model.n}  LOO lambda={model.lam:g}  "
        f"intercept_norm={np.linalg.norm(model.mu):.3f}",
        flush=True,
    )
    print(f"held-out R^2 vs additive = {r2_score(true, pred, additive):+.3f}", flush=True)
    print(f"held-out R^2 vs intercept-only = {r2_score(true, pred, intercept):+.3f}", flush=True)
    cosine = float(np.mean([
        (t @ p) / (np.linalg.norm(t) * np.linalg.norm(p) + 1e-12) for t, p in zip(true, pred)
    ]))
    print(f"held-out mean cosine(pred, true) = {cosine:+.3f}", flush=True)
    print("", flush=True)
    header = (
        f"{'pair':10s} {'||r||':>7s} {'||rhat||':>8s} {'||main||':>8s} "
        f"{'||pair||':>8s} {'main':>7s} {'pair':>7s} {'post_var':>9s}"
    )
    print(header, flush=True)
    names, main_norm, pair_norm = [], [], []
    for i, (a, b) in enumerate(test_pairs):
        dev = pred[i] - model.mu
        denom = max(float(dev @ dev), 1e-12)
        mf = float(main[i] @ dev / denom)
        pf = float(pair[i] @ dev / denom)
        name = f"{a}+{b}"
        names.append(name)
        main_norm.append(float(np.linalg.norm(main[i])))
        pair_norm.append(float(np.linalg.norm(pair[i])))
        print(
            f"{name:10s} {np.linalg.norm(true[i]):7.3f} {np.linalg.norm(pred[i]):8.3f} "
            f"{main_norm[-1]:8.3f} {pair_norm[-1]:8.3f} {mf:7.3f} {pf:7.3f} {var[i]:9.4f}",
            flush=True,
        )

    prop = np.linalg.norm(model.propensity(singles), axis=1)
    order = np.argsort(-prop)
    print("", flush=True)
    print(
        "gene interaction propensity ||g(a)|| (top 5): "
        + ", ".join(f"{singles[i]}={prop[i]:.3f}" for i in order[:5]),
        flush=True,
    )
    print(
        "G10 posterior variance is higher because G10 appears in only two training doubles.",
        flush=True,
    )

    out_dir = os.path.join(os.path.dirname(__file__), "mwe_out")
    os.makedirs(out_dir, exist_ok=True)
    fig_path = os.path.join(out_dir, "mwe_result.png")
    saved = maybe_plot(
        fig_path,
        np.linalg.norm(true, axis=1),
        np.linalg.norm(pred, axis=1),
        names,
        np.asarray(main_norm),
        np.asarray(pair_norm),
        var,
    )
    if saved:
        print(f"wrote {os.path.relpath(saved, ROOT)}", flush=True)
    print("MWE_DONE", flush=True)
    if (not np.isfinite(pred).all()) or r2_score(true, pred, additive) < 0.5:
        raise SystemExit("MWE failed: held-out predictions are not usable")
    if float(np.mean(var[-2:])) <= float(np.mean(var[:2])):
        raise SystemExit("MWE failed: rare-gene pairs should have higher posterior variance")


if __name__ == "__main__":
    main()
