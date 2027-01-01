"""Load and normalize the sentence data (Willett et al. 2021, participant T5).

First step of the sentence-decoder go/no-go: read every session's sentences.mat, drop the
excluded sentences, remove the padding, normalize the neural activity, and report how much
usable data there is.

For each session
  1. Drop the sentences flagged in excludedSentences.
  2. Trim each sentence to numTimeBinsPerSentence (the cube is padded past each sentence's end
     with data from the following sentences).
  3. Subtract, per electrode, the mean of the block the sentence was recorded in.
  4. Divide, per electrode, by the standard deviation of the whole session, computed after
     step 3.

The block means and the session standard deviation use every kept sentence, so they have to be
revisited if a train/test split must not share any statistics.

The label is intendedText: sentencePrompt also contains pause marks and questions, which T5 did
not write. ">" stands for a space and "~" for a period. The dataset documentation says periods were
removed from intendedText, but some "~" remain, so both are converted. Ignore periods when
computing CER.

Usage
    python load_sentences.py
    python load_sentences.py --sessions t5.2019.05.08 t5.2019.11.25
    python load_sentences.py --print-sentences
Needs: numpy, scipy.
"""
import argparse

import numpy as np
from scipy.io import loadmat

from common import ALL_SESSIONS, DATA_ROOT

BIN_SECONDS = 0.01  # one time bin is 10 ms


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sessions", nargs="+", default=ALL_SESSIONS, help="sessions to load (default: all)")
    p.add_argument("--print-sentences", action="store_true",
                   help="also print every sentence with its length and array shape")
    return p.parse_args()


# ---------------------------------------------------------------- normalization
def check_blocks_contiguous(block_nums, session):
    """Raise if a block number reappears after another block has started."""
    n_runs = 1 + np.count_nonzero(np.diff(block_nums))
    n_blocks = len(np.unique(block_nums))
    if n_runs != n_blocks:
        raise ValueError(f"{session}: sentences are not grouped by block "
                         f"({n_blocks} blocks split into {n_runs} runs)")


def subtract_block_means(activities, block_nums):
    """Subtract from each sentence the per-electrode mean of its block. Order is preserved."""
    block_means = {
        block: np.concatenate([a for a, b in zip(activities, block_nums) if b == block]).mean(axis=0)
        for block in np.unique(block_nums)
    }
    return [a - block_means[b] for a, b in zip(activities, block_nums)]


def scale_by_session_std(activities, session):
    """Divide every sentence by the per-electrode standard deviation over the whole session."""
    session_std = np.concatenate(activities).std(axis=0)
    silent = np.flatnonzero(session_std == 0)
    if silent.size:
        raise ValueError(f"{session}: zero standard deviation on electrode(s) {silent.tolist()} "
                         "(0-based), cannot normalize")
    return [a / session_std for a in activities]


# ---------------------------------------------------------------- reading
def get_sentences(session):
    """Return (list of one dict per usable sentence, number of excluded sentences).

    Each dict holds intended_text (as stored), text (">" replaced by a space, "~" by a
    period), raw_activity and normalized_activity (time bins x 192), n_bins, condition and block.
    """
    mat = loadmat(DATA_ROOT / session / "sentences.mat")
    keep = mat["excludedSentences"].ravel() == 0

    texts = [entry[0][0] for entry in mat["intendedText"][keep]]
    conditions = [entry[0][0] for entry in mat["sentenceCondition"][keep]]
    block_nums = mat["sentenceBlockNums"][keep].ravel()
    n_bins = mat["numTimeBinsPerSentence"][keep].ravel()
    raw_activities = [cube[:n] for cube, n in zip(mat["neuralActivityCube"][keep], n_bins)]

    check_blocks_contiguous(block_nums.astype(int), session)
    normalized = scale_by_session_std(subtract_block_means(raw_activities, block_nums), session)

    sentences = [
        {
            "intended_text": intended_text,
            "text": intended_text.replace(">", " ").replace("~", "."),
            "raw_activity": raw,
            "normalized_activity": norm,
            "n_bins": int(length),
            "condition": condition,
            "block": int(block),
        }
        for intended_text, raw, norm, length, condition, block
        in zip(texts, raw_activities, normalized, n_bins, conditions, block_nums)
    ]
    return sentences, int(np.count_nonzero(~keep))


# ---------------------------------------------------------------- reporting
def main():
    args = parse_args()
    total_usable = total_excluded = 0

    for session in args.sessions:
        sentences, n_excluded = get_sentences(session)
        n_usable = len(sentences)
        total_usable += n_usable
        total_excluded += n_excluded
        mean_bins = np.mean([s["n_bins"] for s in sentences])

        print(f"Session: {session}")
        print(f"Usable sentences: {n_usable}/{n_usable + n_excluded}")
        print(f"Mean sentence length: {mean_bins:.1f} bins ({mean_bins * BIN_SECONDS:.1f} s)")
        if args.print_sentences:
            for s in sentences:
                print(f"  {s['n_bins']:>6} bins  {s['raw_activity'].shape}  {s['text']}")
        print("-" * 10)

    print(f"Total usable sentences: {total_usable}/{total_usable + total_excluded}")


if __name__ == "__main__":
    main()