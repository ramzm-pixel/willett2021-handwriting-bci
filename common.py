"""Helpers shared by the scripts in this repo.

Only code that more than one script needs (or is about to need) lives here.

  constants          NEURAL_PREFIX, EXCLUDED (names of the keys in singleLetters.mat),
                     ALL_SESSIONS, DEFAULT_SESSION, DATA_ROOT
  session_paths      default data / results / figures locations of one session
  load_matrix        read the 31 x 31 split-half CSV written by letter_split_half_test.py
  spearman           Spearman correlation of two vectors
  mantel_spearman    Spearman correlation of two letter-by-letter matrices + permutation null
  permutation_p      turn (observed, null) into a p-value for a chosen direction
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

NEURAL_PREFIX = "neuralActivityCube_"
EXCLUDED = {"doNothing"}  # the no-movement condition is not a character
ALL_SESSIONS = ["t5.2019.05.08", "t5.2019.11.25", "t5.2019.12.09", "t5.2019.12.11",
                 "t5.2019.12.18", "t5.2019.12.20", "t5.2020.01.06", "t5.2020.01.08",
                   "t5.2020.01.13", "t5.2020.01.15"]
DEFAULT_SESSION = "t5.2019.05.08"
DATA_ROOT = Path("data/handwritingBCIData/Datasets")


def session_paths(session):
    """Default locations for one session.

    data     the session's singleLetters.mat
    results  results/<session>/   (tables are written here and read back from here)
    figures  figures/<session>/
    """
    return {
        "data": DATA_ROOT / session / "singleLetters.mat",
        "results": Path("results") / session,
        "figures": Path("figures") / session,
    }


def load_matrix(path):
    """Read the CSV written by letter_split_half_test.py -> (letter names, matrix)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    letters = rows[0][1:]
    if [r[0] for r in rows[1:]] != letters:
        raise ValueError("row labels and column labels differ, is this the right file?")
    M = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    return letters, M


def spearman(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def mantel_spearman(S, D, n_perm, seed):
    """Spearman correlation of the upper triangles of S and D, with a permutation null.

    Returns (observed, null), where null holds n_perm correlations obtained by relabeling
    the letters of D (rows and columns together). Use permutation_p to get a p-value.

    Spearman = Pearson on ranks, so both matrices are turned into standardized ranks once.
    A permutation only changes which pair's rank lands where, so each shuffle is cheap.
    """
    n = len(S)
    iu = np.triu_indices(n, k=1)

    def standardized_ranks(M):
        r = rankdata(M[iu])
        return (r - r.mean()) / r.std()

    z_s = standardized_ranks(S)
    z_d = np.zeros((n, n))
    z_d[iu] = standardized_ranks(D)
    z_d = z_d + z_d.T

    observed = float(np.mean(z_s * z_d[iu]))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(n)  # relabel the letters of D
        null[k] = np.mean(z_s * z_d[np.ix_(p, p)][iu])
    return observed, null


def permutation_p(observed, null, alternative="two-sided"):
    """Permutation p-value, (1 + #{null at least as extreme}) / (1 + n_perm).

    alternative: "less" (observed more negative than shuffled), "greater" (more positive)
    or "two-sided".
    """
    if alternative == "less":
        extreme = np.sum(null <= observed)
    elif alternative == "greater":
        extreme = np.sum(null >= observed)
    elif alternative == "two-sided":
        extreme = np.sum(np.abs(null) >= abs(observed))
    else:
        raise ValueError(f"unknown alternative: {alternative}")
    return (1 + extreme) / (1 + len(null))