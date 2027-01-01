"""Turn a list of sentences into one padded batch for CTC training.

For each sentence
  1. Average every BIN_FACTOR time bins of the normalized activity (10 ms -> 20 ms bins).
     Leftover bins at the end are dropped.
  2. Convert the text to integer labels (see labels.py).
Then pad the activity and the labels with zeros to the longest in the batch. CTC needs the true
(unpadded) lengths to ignore the padding, so they are returned too.

Run as a script to build one batch from the first sentences of a session and check it.

Usage
    python batching.py
    python batching.py --session t5.2019.11.25 --n-sentences 16
Needs: numpy, scipy.
"""
import argparse

import numpy as np

from common import DEFAULT_SESSION
from labels import text_to_labels
from load_sentences import get_sentences

BIN_FACTOR = 2  # number of 10 ms bins averaged into one


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default=DEFAULT_SESSION, help="recording session to take sentences from")
    p.add_argument("--n-sentences", type=int, default=8, help="batch size (default: 8)")
    return p.parse_args()


# ---------------------------------------------------------------- batching
def average_bins(activity):
    """(time, electrodes) -> (time // BIN_FACTOR, electrodes), averaging neighboring bins."""
    n_bins = len(activity) // BIN_FACTOR
    trimmed = activity[:n_bins * BIN_FACTOR]
    return trimmed.reshape(n_bins, BIN_FACTOR, activity.shape[1]).mean(axis=1)


def make_batch(sentences):
    """Return (inputs, labels, input_lengths, label_lengths) for a non-empty list of sentences.

    inputs         float32, (batch, longest input, 192)
    labels         int64, (batch, longest label sequence)
    input_lengths  int64, (batch,), lengths after bin averaging
    label_lengths  int64, (batch,)
    """
    activities = [average_bins(s["normalized_activity"]) for s in sentences]
    texts = [text_to_labels(s["text"]) for s in sentences]

    input_lengths = np.array([len(a) for a in activities], dtype=np.int64)
    label_lengths = np.array([len(t) for t in texts], dtype=np.int64)

    inputs = np.zeros((len(sentences), input_lengths.max(), activities[0].shape[1]), dtype=np.float32)
    labels = np.zeros((len(sentences), label_lengths.max()), dtype=np.int64)
    for i, (activity, text) in enumerate(zip(activities, texts)):
        inputs[i, :len(activity)] = activity
        labels[i, :len(text)] = text

    return inputs, labels, input_lengths, label_lengths


# ---------------------------------------------------------------- checking
def check_padding(batch, lengths):
    """Raise if anything past a row's true length is not zero."""
    for i, (row, length) in enumerate(zip(batch, lengths)):
        if np.any(row[length:]):
            raise ValueError(f"non-zero padding in row {i}")


def main():
    args = parse_args()
    sentences, _ = get_sentences(args.session)
    inputs, labels, input_lengths, label_lengths = make_batch(sentences[:args.n_sentences])

    check_padding(inputs, input_lengths)
    check_padding(labels, label_lengths)

    print(f"inputs: {inputs.shape} {inputs.dtype}, true lengths {input_lengths.tolist()}")
    print(f"labels: {labels.shape} {labels.dtype}, true lengths {label_lengths.tolist()}")
    print("Padding is all zeros.")


if __name__ == "__main__":
    main()