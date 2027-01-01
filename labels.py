"""Convert sentence text to integer labels for CTC, and back.

The vocabulary is fixed: a-z . , ' ? and space, numbered 1-31. Label 0 is the CTC blank,
which labels_to_text shows as "#".

Run as a script to check that every sentence of every session survives the round trip
(text -> labels -> text).

Usage
    python labels.py
    python labels.py --sessions t5.2019.05.08 t5.2019.11.25
"""
import argparse
import string

from common import ALL_SESSIONS
from load_sentences import get_sentences

BLANK = 0  # CTC blank label
LETTERS = list(string.ascii_lowercase) + [".", ",", "'", "?", " "]  # labels 1-31, in this order


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sessions", nargs="+", default=ALL_SESSIONS, help="sessions to check (default: all)")
    return p.parse_args()


# ---------------------------------------------------------------- encoding
def text_to_labels(text):
    """Return one label (1-31) per character. Raises ValueError on an unknown character."""
    labels = []
    for letter in text:
        if letter not in LETTERS:
            raise ValueError(f"unknown character {letter!r} in sentence {text!r}")
        labels.append(LETTERS.index(letter) + 1)
    return labels


def labels_to_text(labels):
    """Inverse of text_to_labels. Blanks are shown as "#", nothing is collapsed or removed."""
    return "".join("#" if label == BLANK else LETTERS[label - 1] for label in labels)


# ---------------------------------------------------------------- checking
def check_session(session):
    """Raise if any sentence of the session changes in the round trip. Return the sentence count."""
    sentences, _ = get_sentences(session)
    for sentence in sentences:
        text = sentence["text"]
        if labels_to_text(text_to_labels(text)) != text:
            raise ValueError(f"{session}: sentence changed in the round trip: {text!r}")
    return len(sentences)


def main():
    args = parse_args()
    total = 0

    for session in args.sessions:
        n_sentences = check_session(session)
        total += n_sentences
        print(f"{session}: {n_sentences} sentences OK")

    print(f"All {total} sentences survive the round trip.")


if __name__ == "__main__":
    main()