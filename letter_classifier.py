"""Decode the handwritten letter from neural activity (Willett et al. 2021, participant T5).

Question: how well can the character be read out from the writing-period activity, and do the
classifier's mistakes follow the neural similarity found in rank_letter_pairs.py?

Method
  1. Features: bins 50-150 (writing period) of every trial, averaged into 5 chunks of 20 bins
     per electrode and flattened -> one row per trial (837 x 960).
  2. Model: StandardScaler -> shrinkage LDA. The whole pipeline is fit inside every training
     fold, so nothing leaks from the test block. An optional PCA step (95% of the variance)
     between the two is available with --use-pca. It scored lower (see the README), so it is
     off by default and its output files get the suffix _pca.
  3. Cross-validation: trial k of every letter is roughly the k-th pass through the alphabet, so
     folds are contiguous ranges of that repetition index. Neighboring trials share slow drift
     and never end up on both sides of a split.
  4. Report per-fold top-1 and top-3 accuracy, and a label-shuffle null for the mean accuracy
     (the shuffle goes through exactly the same cross-validation).
  5. Pooled out-of-fold predictions -> row-normalized confusion matrix. Symmetrized,
     C = (cm + cm.T) / 2, it is compared with the neural similarity S from
     results/<session>/split_half_correlations.csv by a Mantel test (Spearman over letter pairs, letter
     labels shuffled). Predicted direction: more similar letters are more confused (rho > 0).

Needs results/<session>/split_half_correlations.csv from letter_split_half_test.py
(same --session). Output goes to results/<session>/ and figures/<session>/.
S and C come from the same recording and S uses all time bins while the classifier uses bins
50-150, so agreement is a consistency check, not an independent confirmation.

Usage
    python letter_classifier.py
    python letter_classifier.py --session t5.2019.11.25
    python letter_classifier.py --n-perm-cv 100 --top 20
    python letter_classifier.py --skip-perm-test
    python letter_classifier.py --use-pca
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from scipy.io import loadmat
from sklearn import base
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (DEFAULT_SESSION, EXCLUDED, NEURAL_PREFIX, load_matrix, mantel_spearman,
                    permutation_p, session_paths)

WINDOW = (50, 150)  # writing period, in 10 ms bins
CHUNK = 20          # bins averaged into one feature chunk


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default=DEFAULT_SESSION,
                   help="recording session; sets the default data, results and figures paths "
                        "(results/<session>/, figures/<session>/)")
    p.add_argument("--data", type=Path, default=None, help="default: <data root>/<session>/singleLetters.mat")
    p.add_argument("--matrix", type=Path, default=None, help="default: results/<session>/split_half_correlations.csv")
    p.add_argument("--figdir", type=Path, default=None, help="default: figures/<session>")
    p.add_argument("--outdir", type=Path, default=None, help="default: results/<session>")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-perm-cv", type=int, default=1000, help="label shuffles for the accuracy null")
    p.add_argument("--n-perm-mantel", type=int, default=10000, help="letter-label shuffles for the Mantel test")
    p.add_argument("--skip-perm-test", action="store_true", help="skip the accuracy null (slow)")
    p.add_argument("--use-pca", action="store_true", help="add a PCA step (95%% variance); output files get the suffix _pca")
    p.add_argument("--top", type=int, default=10, help="how many most-confused pairs to print")
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--n-jobs", type=int, default=-1, help="-1 = all cores")
    args = p.parse_args()
    paths = session_paths(args.session)
    args.data = args.data or paths["data"]
    args.matrix = args.matrix or paths["results"] / "split_half_correlations.csv"
    args.figdir = args.figdir or paths["figures"]
    args.outdir = args.outdir or paths["results"]
    return args


def load_features(path):
    """Return (letter names sorted alphabetically, X (trials, 960), y (letter index), rep (pass index))."""
    raw = loadmat(path)
    letters = sorted(
        key[len(NEURAL_PREFIX):]
        for key in raw
        if key.startswith(NEURAL_PREFIX) and key[len(NEURAL_PREFIX):] not in EXCLUDED
    )
    cubes = [raw[NEURAL_PREFIX + name] for name in letters]
    window = np.concatenate([c[:, WINDOW[0]:WINDOW[1], :] for c in cubes])
    y = np.concatenate([np.full(len(c), i) for i, c in enumerate(cubes)])
    rep = np.concatenate([np.arange(len(c)) for c in cubes])
    X = np.hstack([window[:, a:a + CHUNK, :].mean(axis=1) for a in range(0, WINDOW[1] - WINDOW[0], CHUNK)])
    return letters, X, y, rep


def make_pipeline(use_pca):
    steps = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.95)))
    steps.append(("classifier", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")))
    return Pipeline(steps=steps)


def make_folds(rep, n_folds):
    """(train_idx, test_idx) pairs; each test block is a contiguous range of the repetition index."""
    edge = np.linspace(0, rep.max() + 1, n_folds + 1).astype(int)
    folds = []
    for i in range(n_folds):
        mask = (rep >= edge[i]) & (rep < edge[i + 1])
        folds.append((np.where(~mask)[0], np.where(mask)[0]))
    return folds


def run_cv(pipeline, X, y, folds):
    """Returns (top-1 accuracy per fold, top-3 accuracy per fold, out-of-fold predictions), in fold order."""
    fold_acc = []
    fold_top3 = []
    oof_pred = np.empty(len(y), dtype=int)
    model = base.clone(pipeline)  # a fresh copy, so parallel runs never share state

    for train_idx, test_idx in folds:
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[test_idx])
        top3 = model.classes_[np.argsort(model.predict_proba(X[test_idx]), axis=1)[:, -3:]]
        fold_acc.append((preds == y[test_idx]).mean())
        fold_top3.append((top3 == y[test_idx][:, None]).any(axis=1).mean())
        oof_pred[test_idx] = preds

    return np.array(fold_acc), np.array(fold_top3), oof_pred


def pair_scores(cm, letters):
    """Symmetrized confusion for every pair of different letters, most confused first."""
    pairs = [
        {
            "pair": f"{letters[i]}-{letters[j]}",
            "confusion": (cm[i, j] + cm[j, i]) / 2,
            "i_as_j": cm[i, j],
            "j_as_i": cm[j, i],
        }
        for i, j in zip(*np.triu_indices(len(letters), k=1))
    ]
    pairs.sort(key=lambda d: d["confusion"], reverse=True)
    for rank, d in enumerate(pairs, start=1):
        d["rank"] = rank
    return pairs


def save_confusion_matrix(path, letters, cm):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted"] + letters)
        for name, row in zip(letters, cm):
            writer.writerow([name] + [f"{v:.5f}" for v in row])


def save_pairs(path, pairs):
    fields = ["rank", "pair", "confusion", "i_as_j", "j_as_i"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for d in pairs:
            writer.writerow([d["rank"], d["pair"]] + [f"{d[k]:.5f}" for k in fields[2:]])


def plot_confusion(cm, letters, path):
    fig, ax = plt.subplots(figsize=(12, 12))
    disp = ConfusionMatrixDisplay(cm, display_labels=letters)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=90, colorbar=False,
              include_values=False, im_kw={"vmin": 0, "vmax": 1})
    fig.colorbar(disp.im_, ax=ax, fraction=0.046, pad=0.04)
    for (i, j), v in np.ndenumerate(cm):  # label only the visible off-diagonal confusions
        if i != j and v >= 0.1:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    args.figdir.mkdir(parents=True, exist_ok=True)
    args.outdir.mkdir(parents=True, exist_ok=True)

    letters, X, y, rep = load_features(args.data)
    suffix = "_pca" if args.use_pca else ""
    pipeline = make_pipeline(args.use_pca)
    folds = make_folds(rep, args.n_folds)
    print(f"{len(X)} trials, {len(letters)} letters, {X.shape[1]} features, {len(folds)} contiguous folds")
    print("pipeline:", "scaler -> PCA (95%) -> shrinkage LDA" if args.use_pca else "scaler -> shrinkage LDA")

    fold_acc, fold_top3, oof_pred = run_cv(pipeline, X, y, folds)
    print("Per-fold top-1:", *np.round(fold_acc, 3))
    print("Per-fold top-3:", *np.round(fold_top3, 3))
    print(f"Mean top-1: {fold_acc.mean():.3f}  Std: {fold_acc.std():.3f}  (chance {1 / len(letters):.3f})")
    print(f"Mean top-3: {fold_top3.mean():.3f}")

    if not args.skip_perm_test:
        # Shuffled label vectors are drawn here, in the main process, so the result depends only on --seed.
        rng = np.random.default_rng(args.seed)
        shuffled = [rng.permutation(y) for _ in range(args.n_perm_cv)]
        results = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(run_cv)(pipeline, X, labels, folds) for labels in shuffled)
        null_means = np.array([r[0].mean() for r in results])
        p_value = (1 + np.sum(null_means >= fold_acc.mean())) / (1 + args.n_perm_cv)
        print(f"null: mean {null_means.mean():.4f}, 95th percentile {np.percentile(null_means, 95):.4f}, "
              f"max {null_means.max():.4f}")
        print(f"p = {p_value:.4f}  ({args.n_perm_cv} shuffles; the smallest possible p is "
              f"{1 / (1 + args.n_perm_cv):.4f})")

    cm = confusion_matrix(y, oof_pred, normalize="true")
    save_confusion_matrix(args.outdir / f"confusion_matrix{suffix}.csv", letters, cm)
    plot_confusion(cm, letters, args.figdir / f"confusion_matrix{suffix}.png")

    pairs = pair_scores(cm, letters)
    save_pairs(args.outdir / f"confusion_pairs{suffix}.csv", pairs)
    print(f"\nTop {args.top} pairs of letters confused with each other:")
    for d in pairs[:args.top]:
        print(f"  {d['rank']:>3}. {d['pair']:<24} {d['confusion']:.3f}")

    names, M = load_matrix(args.matrix)
    assert names == letters, "letter order differs between the split-half CSV and the classifier"
    S = (M + M.T) / 2
    C = (cm + cm.T) / 2

    iu = np.triu_indices(len(letters), k=1)
    if not (C[iu] > 0).any():
        print("\nNo confusions between different letters, so there is nothing to correlate with S.")
        return
    rho, null = mantel_spearman(S, C, args.n_perm_mantel, args.seed)
    print(f"\nSpearman(S, C) = {rho:.3f}  (positive = more similar letters are more confused; "
          f"nonzero confusion pairs: {(C[iu] > 0).sum()} of {len(iu[0])})")
    print(f"Mantel p: greater {permutation_p(rho, null, 'greater'):.4f}, "
          f"two-sided {permutation_p(rho, null):.4f}  ({args.n_perm_mantel} shuffles)")

    print(f"\nfigure in {args.figdir}/confusion_matrix{suffix}.png, tables in {args.outdir}/")


if __name__ == "__main__":
    main()