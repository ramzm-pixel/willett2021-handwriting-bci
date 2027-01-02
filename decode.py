"""Turn the model's output into text and score it with the character error rate (CER).

Greedy decoding
  1. Take the most probable label at each time step, up to the sentence's true length.
  2. Collapse repeats.
  3. Remove the CTC blanks.

CER = total edit distance / total reference characters, over all sentences, with periods removed
from both prediction and reference. It can exceed 1 when predictions are much longer than the
references.

Run as a script to check both functions on small known cases, then score an untrained model on one
batch of real sentences.

Usage
    python decode.py
    python decode.py --session t5.2019.11.25 --n-sentences 16
Needs: numpy, scipy, torch, rapidfuzz.
"""
import argparse

import torch
from rapidfuzz.distance import Levenshtein

from batching import make_batch
from common import DEFAULT_SESSION
from labels import BLANK, labels_to_text
from load_sentences import get_sentences
from model import NeuralNetwork


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default=DEFAULT_SESSION, help="recording session to take sentences from")
    p.add_argument("--n-sentences", type=int, default=8, help="batch size (default: 8)")
    return p.parse_args()


# ---------------------------------------------------------------- decoding
def greedy_decode(log_probs, input_length):
    """Decode one sentence. log_probs is (time, classes); time steps past input_length are padding."""
    best = log_probs[:input_length].argmax(dim=-1).tolist()
    collapsed = [label for i, label in enumerate(best) if i == 0 or label != best[i - 1]]
    return labels_to_text([label for label in collapsed if label != BLANK])


# ---------------------------------------------------------------- scoring
def cer(predictions, references):
    """Character error rate of a list of predicted strings against the reference strings."""
    predictions = [text.replace(".", "") for text in predictions]
    references = [text.replace(".", "") for text in references]
    distance = sum(Levenshtein.distance(p, r) for p, r in zip(predictions, references, strict=True))
    return distance / sum(len(r) for r in references)


# ---------------------------------------------------------------- checking
def check_known_cases():
    """Raise if decoding or CER gives a wrong answer on a small case."""
    for labels, expected in (([1, 1, 0, 1, 2, 2], "aab"), ([0, 0, 0], "")):
        log_probs = torch.nn.functional.one_hot(torch.tensor(labels), num_classes=32)
        result = greedy_decode(log_probs, len(labels))
        if result != expected:
            raise ValueError(f"decoding {labels}: got {result!r}, expected {expected!r}")

    for prediction, reference, expected in (("cat", "cart", 1 / 4), ("cart", "cat", 1 / 3), ("a.b", "ab", 0.0)):
        result = cer([prediction], [reference])
        if abs(result - expected) > 1e-9:
            raise ValueError(f"CER of {prediction!r} vs {reference!r}: got {result}, expected {expected}")


def main():
    args = parse_args()
    check_known_cases()
    print("Known cases OK.")

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")

    sentences, _ = get_sentences(args.session)
    inputs, labels, input_lengths, label_lengths = make_batch(sentences[:args.n_sentences])
    inputs = torch.from_numpy(inputs).to(device)

    model = NeuralNetwork().to(device)
    model.eval()
    with torch.no_grad():
        log_probs = model(inputs)

    predictions = [greedy_decode(row, length) for row, length in zip(log_probs, input_lengths)]
    references = [labels_to_text(row[:length]) for row, length in zip(labels, label_lengths)]
    print(f"CER of the untrained model: {cer(predictions, references):.3f}")


if __name__ == "__main__":
    main()