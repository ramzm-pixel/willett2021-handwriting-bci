"""Convert sentence text to integer labels for CTC, and back.

The vocabulary is fixed: a-z . , ' ? and space, numbered 1-31. Label 0 is the CTC blank,
which labels_to_text shows as "#".

Run as a script to check that every sentence survives the round trip.

Usage
    python labels.py
    python labels.py --sessions t5.2019.05.08
"""

from load_sentences import get_sentences
from common import ALL_SESSIONS
import string
import argparse

LETTERS = list(string.ascii_lowercase) + [".", ",", "'", "?", " "]

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sessions", nargs="+", default=ALL_SESSIONS, help="sessions to test (default: all)")
    return p.parse_args()

def text_to_labels(text):
    labels = []
    for letter in text:
        try:
            labels.append(LETTERS.index(letter) + 1)
        except ValueError:
            raise ValueError(f"'{letter}' is an unknown character")

    return labels

def labels_to_text(labels):
    text = ""
    for label in labels:
        text += LETTERS[label - 1] if label != 0 else "#"

    return text

def test_session(session):
    sentences, _ = get_sentences(session)
    for sentence in sentences:
        assert sentence['text'] == labels_to_text(text_to_labels(sentence['text'])), f"Text labeled incorrectly.\nSentence: {sentence['text']}.\nSession: {session}"

def main():
    p = parse_args()
    sessions = p.sessions

    for session in sessions:
        test_session(session)

    print("All sentences in all sessions labeled succesfully.")

if __name__ == "__main__":
    main()