"""Cross-session summary of the letter analyses (Willett et al. 2021, participant T5).

Question: do the results of Steps 1-4 replicate from session to session, is the neural
similarity of one session predictive of the classifier errors of another, and do the conclusions
survive differences in trial count between sessions?

Reads only the CSVs the other scripts already wrote, one folder per session:
    results/<session>/split_half_correlations.csv   (Step 1, 31 x 31, even x odd)   -> S
    results/<session>/confusion_matrix.csv          (Step 4, row-normalized)         -> C
    results/<session>/confusion_matrix_pca.csv      (Step 4 with --use-pca, optional)
A session missing a file is used wherever its files allow. A split-half CSV stored elsewhere can
be passed with --s-csv SESSION=PATH (repeatable), e.g.
    --s-csv t5.2019.05.08=results/split_half_correlations.csv

All sessions are kept. Trials per letter are shown next to every metric.
  * Trials per letter are inferred from the confusion matrix (every entry is count / n, so n is the
    smallest value that makes all entries whole numbers). The inferred values are printed; check
    them. Override or supply with --trials SESSION=N (repeatable); needed for sessions without a
    confusion matrix.
  * S = symmetrized split-half matrix, C = symmetrized confusion matrix, compared over the 465
    letter pairs by Spearman rho. Mantel p: letter labels shuffled, so pairs that share a letter
    stay linked.

What it does
  1. Per-session table: trials per letter, within/between-letter r, the Step 1 statistic
     (within - between), within-letter r projected to a common trial count (Spearman-Brown, an
     approximation), accuracy with and without PCA, S vs C in the same session, and C vs S of all
     OTHER sessions (more independent: S and C no longer share a recording).
  2. Session x session agreement (S vs S, C vs C) with a Mantel p per session pair, and the same
     agreement grouped by the trial counts of the two sessions.
  3. Summaries as unweighted mean, mean weighted by trials per letter, median and IQR, min, max.
     Session-pair agreement is weighted by the smaller of the two trial counts.
  4. Sensitivity: everything above repeated for (a) all sessions, (b) only sessions with the most
     common trial count, (c) all sessions except the largest trial count (when that differs).
  5. Consensus S (mean of per-session z-scored similarities), equal weights vs weights by trial
     count, how stable each pair is, and split-half checks of the consensus.
  6. Per-letter accuracy across sessions, no-PCA vs PCA, agreement vs the days between sessions.

Not in the CSVs, so not recomputed here: the Step 1 permutation p (at its floor of 0.001 in every
log you showed), the accuracy shuffle p, and the Step 3 results.

Accuracy = mean of the diagonal of the row-normalized confusion matrix (equals the mean top-1
accuracy of letter_classifier.py when every letter has the same number of trials).

Usage
    python cross_session_summary.py
    python cross_session_summary.py --s-csv t5.2019.05.08=results/split_half_correlations.csv
    python cross_session_summary.py --trials t5.2019.05.08=27 --n-perm 10000
Needs: numpy, scipy, matplotlib.
"""
import argparse
import csv
import datetime as dt
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr


def keyval(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    k, v = text.split("=", 1)
    return k, v


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--pattern", default="t5.*", help="glob for the session folders inside --results-dir")
    p.add_argument("--exclude", nargs="*", default=[], help="session folder names to leave out (default: none)")
    p.add_argument("--s-csv", type=keyval, action="append", default=[], metavar="SESSION=PATH",
                   help="split-half CSV for a session whose folder has none")
    p.add_argument("--trials", type=keyval, action="append", default=[], metavar="SESSION=N",
                   help="trials per letter of a session, overriding the inferred value")
    p.add_argument("--outdir", type=Path, default=Path("results/cross_session"))
    p.add_argument("--figdir", type=Path, default=Path("figures/cross_session"))
    p.add_argument("--n-perm", type=int, default=5000, help="letter-label shuffles per Mantel test")
    p.add_argument("--n-splits", type=int, default=200, help="random session halves for the consensus check")
    p.add_argument("--top", type=int, default=15, help="size of the 'most similar pairs' lists")
    p.add_argument("--seed", type=int, default=47)
    return p.parse_args()


# ---------------------------------------------------------------- reading
def read_matrix(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0][1:], np.array([[float(v) for v in r[1:]] for r in rows[1:]])


def collect(results_dir, pattern, exclude, s_override):
    """Return letter names and {session: matrix} for S, C and C with PCA."""
    S, C, Cp = {}, {}, {}
    names = None

    def add(store, session, path):
        nonlocal names
        n, M = read_matrix(path)
        if names is None:
            names = n
        assert n == names, f"letter order in {path} differs from the first file read"
        store[session] = M

    for d in sorted(results_dir.glob(pattern)):
        if not d.is_dir() or d.name in exclude:
            continue
        for store, fname in ((S, "split_half_correlations.csv"),
                             (C, "confusion_matrix.csv"),
                             (Cp, "confusion_matrix_pca.csv")):
            if (d / fname).exists():
                add(store, d.name, d / fname)
    for session, path in s_override.items():
        if session in exclude:
            continue
        if not Path(path).exists():
            raise SystemExit(f"--s-csv file not found: {path}")
        add(S, session, Path(path))
    if names is None:
        raise SystemExit(f"no session folders matching {pattern!r} with CSVs found in {results_dir}")
    return names, S, C, Cp


def infer_trials(cm, max_n=200, tol=2e-3):
    """Smallest n for which every entry of the row-normalized matrix is a whole count / n."""
    for n in range(1, max_n + 1):
        x = cm * n
        if np.all(np.abs(x - np.round(x)) < tol):
            return float(n)
    return np.nan


def session_date(name):
    y, m, d = name.split(".")[1:4]
    return dt.date(int(y), int(m), int(d))


# ---------------------------------------------------------------- statistics
def sym(M):
    return (M + M.T) / 2


def fill(v, n):
    """Symmetric matrix (zero diagonal) from the upper-triangle vector v."""
    M = np.zeros((n, n))
    M[np.triu_indices(n, 1)] = v
    return M + M.T


def zscore(v):
    return (v - v.mean()) / v.std()


def mantel(A, B, n_perm, rng):
    """Spearman rho between the upper triangles of symmetric A and B.

    p-values come from shuffling the letter labels of B (rows and columns together).
    Returns (rho, p_greater, p_two_sided); nan if either side is constant.
    """
    n = len(A)
    iu = np.triu_indices(n, 1)
    ra = rankdata(A[iu])
    ra = ra - ra.mean()
    rb = np.zeros((n, n))
    rb[iu] = rankdata(B[iu])
    rb = rb + rb.T
    b_mean = rb[iu].mean()
    norm = np.linalg.norm(ra) * np.linalg.norm(rb[iu] - b_mean)
    if norm == 0:
        return np.nan, np.nan, np.nan
    rho = float(ra @ (rb[iu] - b_mean) / norm)
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(n)
        null[k] = ra @ (rb[np.ix_(p, p)][iu] - b_mean) / norm
    p_greater = (1 + np.sum(null >= rho)) / (1 + n_perm)
    p_two = (1 + np.sum(np.abs(null) >= abs(rho))) / (1 + n_perm)
    return rho, p_greater, p_two


def spearman_brown(r, n_trials, target_trials):
    """Project a split-half r (halves of n_trials/2 trials) to halves of target_trials/2 trials.

    Treats r as the reliability of an average of m trials, back-solves the single-trial value, and
    projects forward. Approximate: r here is a correlation of grand-mean-subtracted patterns.
    """
    if np.isnan(r) or np.isnan(n_trials) or np.isnan(target_trials) or r <= 0 or r >= 1:
        return np.nan
    m, m2 = n_trials / 2, target_trials / 2
    single = r / (m - (m - 1) * r)
    return float(m2 * single / (1 + (m2 - 1) * single))


def summarize(values, weights):
    """Unweighted mean, weighted mean, median, quartiles, min, max (nan values dropped)."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    keep = ~np.isnan(v)
    v, w = v[keep], w[keep]
    if len(v) == 0:
        return dict(n=0, mean=np.nan, wmean=np.nan, median=np.nan, q25=np.nan, q75=np.nan, min=np.nan, max=np.nan)
    ok = ~np.isnan(w)
    wmean = float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan
    return dict(n=len(v), mean=float(v.mean()), wmean=wmean, median=float(np.median(v)),
                q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                min=float(v.min()), max=float(v.max()))


# ---------------------------------------------------------------- output helpers
def fmt(v, width=0, digits=3):
    s = "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"
    return s.rjust(width)


def save_table(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in rows:
            w.writerow([f"{r[k]:.5f}" if isinstance(r[k], (float, np.floating)) else r[k] for k in fields])


def save_matrix(path, labels, M, corner=""):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([corner] + list(labels))
        for name, row in zip(labels, M):
            w.writerow([name] + [f"{v:.5f}" for v in row])


def short(name):
    return name.replace("t5.", "")


def heatmap(ax, R, labels, title, vmin, vmax):
    im = ax.imshow(R, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(title, fontsize=10)
    mid = (vmin + vmax) / 2
    for (i, j), v in np.ndenumerate(R):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v < mid else "black")
    return im


def print_summary_rows(title, rows):
    print(f"  {title}")
    print(f"    {'metric':<22}{'n':>3}{'mean':>8}{'w.mean':>8}{'median':>8}{'q25':>8}{'q75':>8}{'min':>8}{'max':>8}")
    for metric, s in rows:
        print(f"    {metric:<22}{s['n']:>3}{fmt(s['mean'], 8)}{fmt(s['wmean'], 8)}{fmt(s['median'], 8)}"
              f"{fmt(s['q25'], 8)}{fmt(s['q75'], 8)}{fmt(s['min'], 8)}{fmt(s['max'], 8)}")


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    args.figdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    names, S, C, Cp = collect(args.results_dir, args.pattern, set(args.exclude), dict(args.s_csv))
    n = len(names)
    iu = np.triu_indices(n, 1)
    sessions = sorted(set(S) | set(C))
    s_sessions = sorted(S)
    c_sessions = sorted(C)

    # trials per letter: inferred from the confusion matrix, overridden by --trials
    ntr = {s: (infer_trials(C[s]) if s in C else np.nan) for s in sessions}
    for s, v in args.trials:
        ntr[s] = float(v)
    print(f"{n} letters, {len(iu[0])} pairs, {len(sessions)} sessions, {args.n_perm} shuffles per Mantel test, seed {args.seed}")
    print("trials per letter (inferred from the confusion matrix unless given with --trials; CHECK THESE):")
    for s in sessions:
        src = "given" if any(k == s for k, _ in args.trials) else ("inferred" if s in C else "unknown")
        print(f"  {short(s):<12} {fmt(ntr[s], 4, 0)}  ({src}; S: {'yes' if s in S else 'no'}, C: {'yes' if s in C else 'no'})")
    missing_n = [s for s in sessions if np.isnan(ntr[s])]
    if missing_n:
        print(f"WARNING: no trial count for {', '.join(missing_n)}; they are left out of weighted summaries")

    known = [v for v in ntr.values() if not np.isnan(v)]
    modal_n = max(set(known), key=lambda v: (known.count(v), -v)) if known else np.nan

    Sp = {s: sym(S[s])[iu] for s in s_sessions}
    Sz = {s: zscore(v) for s, v in Sp.items()}
    Cpair = {s: sym(C[s])[iu] for s in c_sessions}
    w_of = lambda s: ntr.get(s, np.nan)

    def consensus_of(pool, weighted):
        pool = [o for o in pool if o in Sz]
        if not pool:
            return None
        w = np.array([w_of(o) for o in pool]) if weighted else np.ones(len(pool))
        if weighted and np.isnan(w).any():
            return None
        return np.average(np.stack([Sz[o] for o in pool]), axis=0, weights=w)

    # ------------------------------------------------------------ subsets
    subsets = {"all": list(sessions)}
    if known:
        sub = [s for s in sessions if ntr[s] == modal_n]
        if set(sub) != set(sessions):
            subsets[f"only n={modal_n:g}"] = sub
        smaller = [s for s in sessions if ntr[s] < max(known)] if len(set(known)) > 1 else []
        if smaller and set(smaller) not in (set(sessions), set(sub)):
            subsets[f"without n={max(known):g}"] = smaller
    print("\nsubsets used for the sensitivity check: " +
          "; ".join(f"'{k}' ({len(v)} sessions)" for k, v in subsets.items()))

    # ------------------------------------------------------------ per-session base metrics
    base = {}
    for s in sessions:
        r = {"session": s, "trials_per_letter": ntr[s], "within_r": np.nan, "between_r": np.nan, "stat": np.nan,
             "within_r_sb": np.nan, "acc": np.nan, "acc_pca": np.nan, "pairs_confused": np.nan,
             "rho_own": np.nan, "p_own": np.nan}
        if s in S:
            M = S[s]
            r["within_r"] = np.trace(M) / n
            r["between_r"] = (M.sum() - np.trace(M)) / (n * n - n)
            r["stat"] = r["within_r"] - r["between_r"]
            r["within_r_sb"] = spearman_brown(r["within_r"], ntr[s], modal_n)
        if s in C:
            r["acc"] = np.trace(C[s]) / n
            r["pairs_confused"] = int((Cpair[s] > 0).sum())
            if s in Cp:
                r["acc_pca"] = np.trace(Cp[s]) / n
            if s in S and (Cpair[s] > 0).any():
                r["rho_own"], r["p_own"], _ = mantel(sym(S[s]), sym(C[s]), args.n_perm, rng)
        base[s] = r

    # ------------------------------------------------------------ 1. per-session table
    print("\n=== 1. Per session (all sessions) ===")
    print("n = trials per letter; within r SB = within-letter r projected to "
          f"{modal_n:g} trials per letter (Spearman-Brown, approximate)")
    print("rho_own = S vs C of the same session; rho_held = C vs consensus S of all OTHER sessions "
          "(equal weights; _w = weighted by n)")
    rows = []
    for s in sessions:
        r = dict(base[s])
        for tag, weighted in (("", False), ("_w", True)):
            r["rho_heldout" + tag] = r["p_heldout" + tag] = np.nan
            if s in C and (Cpair[s] > 0).any():
                cons = consensus_of([o for o in subsets["all"] if o != s], weighted)
                if cons is not None:
                    r["rho_heldout" + tag], r["p_heldout" + tag], _ = mantel(fill(cons, n), sym(C[s]), args.n_perm, rng)
        rows.append(r)
    fields = ["session", "trials_per_letter", "within_r", "between_r", "stat", "within_r_sb", "acc", "acc_pca",
              "pairs_confused", "rho_own", "p_own", "rho_heldout", "p_heldout", "rho_heldout_w", "p_heldout_w"]
    save_table(args.outdir / "per_session.csv", rows, fields)
    print(f"{'session':<12}{'n':>4}{'within r':>9}{'between':>9}{'stat':>7}{'SB':>7}{'acc':>7}{'PCA':>7}"
          f"{'confused':>9}{'rho_own':>9}{'p':>8}{'rho_held':>9}{'p':>8}{'rho_held_w':>11}")
    for r in rows:
        print(f"{short(r['session']):<12}{fmt(r['trials_per_letter'], 4, 0)}{fmt(r['within_r'], 9)}{fmt(r['between_r'], 9)}"
              f"{fmt(r['stat'], 7)}{fmt(r['within_r_sb'], 7)}{fmt(r['acc'], 7)}{fmt(r['acc_pca'], 7)}"
              f"{fmt(r['pairs_confused'], 9, 0)}{fmt(r['rho_own'], 9)}{fmt(r['p_own'], 8, 4)}"
              f"{fmt(r['rho_heldout'], 9)}{fmt(r['p_heldout'], 8, 4)}{fmt(r['rho_heldout_w'], 11)}")
    by_session = {r["session"]: r for r in rows}

    # ------------------------------------------------------------ 2. pairwise agreement (computed once, all sessions)
    long_rows = []
    agree = {}
    for kind, store in (("S", {s: sym(S[s]) for s in s_sessions}), ("C", {s: sym(C[s]) for s in c_sessions})):
        keys = list(store)
        R = np.eye(len(keys))
        for (i, a), (j, b) in combinations(enumerate(keys), 2):
            rho, pg, p2 = mantel(store[a], store[b], args.n_perm, rng)
            R[i, j] = R[j, i] = rho
            long_rows.append({"kind": kind, "a": a, "b": b, "n_a": ntr[a], "n_b": ntr[b],
                              "day_gap": abs((session_date(a) - session_date(b)).days),
                              "rho": rho, "p_greater": pg, "p_two_sided": p2})
        agree[kind] = (keys, R)
        if len(keys) >= 2:
            save_matrix(args.outdir / f"agreement_{kind}.csv", keys, R, corner="session")
    save_table(args.outdir / "agreement_pairs.csv", long_rows,
               ["kind", "a", "b", "n_a", "n_b", "day_gap", "rho", "p_greater", "p_two_sided"])

    print("\n=== 2. Agreement between sessions, grouped by the trial counts of the two sessions ===")
    for kind in ("S", "C"):
        sub = [r for r in long_rows if r["kind"] == kind]
        if not sub:
            continue
        groups = {}
        for r in sub:
            key = tuple(sorted((r["n_a"], r["n_b"]), key=lambda v: (np.isnan(v), v)))
            groups.setdefault(key, []).append(r)
        print(f"  {kind} vs {kind} (Spearman over letter pairs)")
        print(f"    {'trials (a, b)':<16}{'session pairs':>14}{'mean rho':>10}{'min':>8}{'max':>8}{'max Mantel p':>14}")
        for key, g in sorted(groups.items(), key=lambda kv: kv[0]):
            rho = np.array([r["rho"] for r in g])
            print(f"    {str(tuple(int(k) if not np.isnan(k) else '?' for k in key)):<16}{len(g):>14}{rho.mean():>10.3f}"
                  f"{rho.min():>8.3f}{rho.max():>8.3f}{max(r['p_greater'] for r in g):>14.4f}")

    # figure
    figs = [(kind, keys, R) for kind, (keys, R) in agree.items() if len(keys) >= 2]
    if figs:
        fig, axes = plt.subplots(1, len(figs), figsize=(6.8 * len(figs), 6.4), squeeze=False)
        for ax, (kind, keys, R) in zip(axes[0], figs):
            vals = R[np.triu_indices(len(R), 1)]
            labels = [f"{short(s)} (n={ntr[s]:g})" for s in keys]
            im = heatmap(ax, R, labels, f"{kind} vs {kind}: Spearman over letter pairs", min(0, vals.min()), 1)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(args.figdir / "session_agreement.png", dpi=200)
        plt.close(fig)

    # ------------------------------------------------------------ 3/4. summaries and sensitivity per subset
    print("\n=== 3. Summaries by subset of sessions (sensitivity check) ===")
    print("w.mean = mean weighted by trials per letter; pair agreement is weighted by the smaller n of the two sessions")
    summary_out = []
    for sname, pool in subsets.items():
        print(f"\n-- subset '{sname}': {len(pool)} sessions: {', '.join(short(s) for s in pool)}")
        metric_rows = []
        # held-out consensus rebuilt from this subset only
        held = {}
        for s in pool:
            for tag, weighted in (("rho_heldout", False), ("rho_heldout_w", True)):
                v = np.nan
                if s in C and (Cpair[s] > 0).any():
                    cons = consensus_of([o for o in pool if o != s], weighted)
                    if cons is not None:
                        v = mantel(fill(cons, n), sym(C[s]), max(200, args.n_perm // 5), rng)[0]
                held[(s, tag)] = v
        w = [w_of(s) for s in pool]
        for metric in ("within_r", "between_r", "stat", "within_r_sb", "acc", "acc_pca", "rho_own"):
            metric_rows.append((metric, summarize([base[s][metric] for s in pool], w)))
        for tag in ("rho_heldout", "rho_heldout_w"):
            metric_rows.append((tag, summarize([held[(s, tag)] for s in pool], w)))
        print_summary_rows("per-session metrics", metric_rows)
        for metric, st in metric_rows:
            summary_out.append({"subset": sname, "kind": "session", "metric": metric, **st})

        pair_rows = []
        for kind in ("S", "C"):
            sub = [r for r in long_rows if r["kind"] == kind and r["a"] in pool and r["b"] in pool]
            if sub:
                st = summarize([r["rho"] for r in sub], [min(r["n_a"], r["n_b"]) for r in sub])
                pair_rows.append((f"{kind}-{kind} agreement", st))
                summary_out.append({"subset": sname, "kind": "pair", "metric": f"{kind}-{kind}", **st})
        if pair_rows:
            print_summary_rows("agreement between session pairs (Spearman rho)", pair_rows)

        # consensus: equal vs weighted
        ce, cw = consensus_of(pool, False), consensus_of(pool, True)
        if ce is not None and len(pool) >= 2:
            line = f"  consensus S of this subset: {len([s for s in pool if s in Sz])} sessions"
            if cw is not None and len(set(w_of(s) for s in pool if s in Sz)) > 1:
                k = args.top
                top_e, top_w = set(np.argsort(-ce)[:k]), set(np.argsort(-cw)[:k])
                line += (f"; equal vs weighted-by-n consensus: rho {spearmanr(ce, cw)[0]:.3f}, "
                         f"top-{k} pairs shared {len(top_e & top_w)}/{k}")
            print(line)
        pool_s = [s for s in pool if s in Sz]
        if len(pool_s) >= 2:
            loo = [spearmanr(Sz[s], np.mean([Sz[o] for o in pool_s if o != s], axis=0))[0] for s in pool_s]
            print(f"  one session vs mean of the others (S): mean {np.mean(loo):.3f}, "
                  f"min {np.min(loo):.3f} ({short(pool_s[int(np.argmin(loo))])}), max {np.max(loo):.3f}")
        if len(pool_s) >= 4:
            half = len(pool_s) // 2
            rhos = []
            for _ in range(args.n_splits):
                perm = rng.permutation(len(pool_s))
                a = np.mean([Sz[pool_s[i]] for i in perm[:half]], axis=0)
                b = np.mean([Sz[pool_s[i]] for i in perm[half:2 * half]], axis=0)
                rhos.append(spearmanr(a, b)[0])
            print(f"  consensus of {half} sessions vs consensus of another {half}: mean rho {np.mean(rhos):.3f} "
                  f"(2.5-97.5%: {np.percentile(rhos, 2.5):.3f}-{np.percentile(rhos, 97.5):.3f}, {args.n_splits} splits)")
        # PCA comparison
        both = [s for s in pool if not np.isnan(base[s]["acc"]) and not np.isnan(base[s]["acc_pca"])]
        if both:
            d = np.array([base[s]["acc"] - base[s]["acc_pca"] for s in both])
            print(f"  no PCA minus PCA accuracy: mean {d.mean():+.3f}, no-PCA higher in {int((d > 0).sum())} of {len(d)} sessions")
    save_table(args.outdir / "summary_by_subset.csv", summary_out,
               ["subset", "kind", "metric", "n", "mean", "wmean", "median", "q25", "q75", "min", "max"])

    # ------------------------------------------------------------ 5. consensus pair stability (all sessions)
    print(f"\n=== 4. Consensus pairs, all sessions with S ({len(s_sessions)}) ===")
    if len(s_sessions) >= 2:
        Z = np.stack([Sz[s] for s in s_sessions])
        ce = consensus_of(s_sessions, False)
        cw = consensus_of(s_sessions, True)
        ranks = np.stack([rankdata(-v) for v in Z])
        in_top = (ranks <= args.top).sum(axis=0)
        confused = np.stack([Cpair[s] > 0 for s in c_sessions]).sum(axis=0) if c_sessions else np.zeros(len(ce), int)
        mean_conf = np.mean([Cpair[s] for s in c_sessions], axis=0) if c_sessions else np.zeros(len(ce))
        stab = []
        for rank, k in enumerate(np.argsort(-ce), start=1):
            stab.append({"rank": rank, "pair": f"{names[iu[0][k]]}-{names[iu[1][k]]}", "mean_z": ce[k],
                         "mean_z_weighted": cw[k] if cw is not None else np.nan,
                         "mean_session_rank": ranks[:, k].mean(), f"n_sessions_in_top{args.top}": int(in_top[k]),
                         "n_sessions_confused": int(confused[k]), "mean_confusion": mean_conf[k]})
        save_table(args.outdir / "pair_stability.csv", stab,
                   ["rank", "pair", "mean_z", "mean_z_weighted", "mean_session_rank",
                    f"n_sessions_in_top{args.top}", "n_sessions_confused", "mean_confusion"])
        print(f"{'rank':>4}  {'pair':<26}{'mean z':>7}{'mean rank':>10}{'in top ' + str(args.top):>10}{'confused in':>12}")
        for r in stab[:args.top]:
            print(f"{r['rank']:>4}  {r['pair']:<26}{r['mean_z']:>7.2f}{r['mean_session_rank']:>10.1f}"
                  f"{r[f'n_sessions_in_top{args.top}']:>7}/{len(s_sessions):<2}{r['n_sessions_confused']:>9}/{len(c_sessions)}")
        raw_mean = np.mean([S[s] for s in s_sessions], axis=0)
        save_matrix(args.outdir / "consensus_split_half_correlations.csv", names, raw_mean, corner="even \\ odd")
        save_matrix(args.outdir / "consensus_z_pairs.csv", names, fill(ce, n), corner="mean z")
        print(f"consensus matrix for trajectory_vs_neural.py --matrix: {args.outdir}/consensus_split_half_correlations.csv")

    # ------------------------------------------------------------ 6. time gap
    print("\n=== 5. Does agreement fall with the time between sessions? (descriptive) ===")
    for kind in ("S", "C"):
        sub = [r for r in long_rows if r["kind"] == kind]
        if len(sub) >= 5:
            rho, _ = spearmanr([r["day_gap"] for r in sub], [r["rho"] for r in sub])
            same = [r for r in sub if r["n_a"] == r["n_b"] == modal_n]
            extra = ""
            if same and len(same) < len(sub) and len(same) >= 5:
                extra = (f"; among pairs with both sessions at n={modal_n:g}: "
                         f"{spearmanr([r['day_gap'] for r in same], [r['rho'] for r in same])[0]:.3f} over {len(same)} pairs")
            print(f"  {kind}: Spearman(day gap, session-pair rho) = {rho:.3f} over {len(sub)} pairs{extra} "
                  f"(pairs share sessions, so no p-value)")

    # ------------------------------------------------------------ 7. per-letter accuracy
    print("\n=== 6. Accuracy per letter across sessions (diagonal of the confusion matrix) ===")
    if c_sessions:
        acc = np.stack([np.diag(C[s]) for s in c_sessions], axis=1)
        with open(args.outdir / "per_letter_accuracy.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["letter"] + c_sessions + ["mean", "std", "min"])
            for name, row in zip(names, acc):
                w.writerow([name] + [f"{v:.3f}" for v in row] + [f"{row.mean():.3f}", f"{row.std():.3f}", f"{row.min():.3f}"])
        order = np.argsort(acc.mean(axis=1))
        print("lowest mean accuracy: " + ", ".join(f"{names[k]} {acc[k].mean():.2f}" for k in order[:6]))
        print("highest mean accuracy: " + ", ".join(f"{names[k]} {acc[k].mean():.2f}" for k in order[::-1][:6]))
        print("  weakest letters, accuracy per session in this order: " +
              ", ".join(f"{short(s)}(n={ntr[s]:g})" for s in c_sessions))
        for k in order[:6]:
            print(f"  {names[k]:<12}" + " ".join(f"{v:.2f}" for v in acc[k]))
        fig, ax = plt.subplots(figsize=(1.5 + 0.7 * len(c_sessions), 9))
        im = ax.imshow(acc, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(c_sessions)))
        ax.set_xticklabels([f"{short(s)} (n={ntr[s]:g})" for s in c_sessions], rotation=90, fontsize=7)
        ax.set_yticks(range(n))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_title("Per-letter accuracy", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(args.figdir / "per_letter_accuracy.png", dpi=200)
        plt.close(fig)

    print(f"\ntables in {args.outdir}/, figures in {args.figdir}/")


if __name__ == "__main__":
    main()