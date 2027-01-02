"""Gate A of the sentence-decoder go/no-go: can the GRU memorize 8 training sentences?

Trains the model in model.py with CTC loss on one fixed batch, to check that the data, labels,
model, loss and decoder work together. It says nothing about generalization: the model sees the
same sentences at every step and is scored on them.

  1. Take the first 8 sentences of the training blocks of session t5.2019.05.08.
  2. At every step: forward pass, CTC loss, backward pass, clip the gradient norm, Adam update.
  3. Every 50 steps, decode the batch greedily and print the loss, the CER and one sentence.
  4. Pass as soon as the CER is 5% or lower, fail if that has not happened after the last step.

No regularization and no smoothing. The trained model is not saved.

Usage
    python train.py
    python train.py --steps 100
Needs: numpy, scipy, torch, rapidfuzz.
"""
import argparse
import time

import torch
from torch import nn

from batching import make_batch
from common import DEFAULT_SESSION
from decode import cer, greedy_decode
from labels import BLANK, labels_to_text
from load_sentences import get_sentences
from model import NeuralNetwork

TRAIN_BLOCKS = (6, 8, 10, 14, 18, 22, 24)  # of DEFAULT_SESSION; 16 is validation, 12 and 20 are test
N_SENTENCES = 8
LEARNING_RATE = 1e-3
MAX_GRAD_NORM = 10
EVAL_EVERY = 50
GATE_A_CER = 0.05
SEED = 47


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=1000, help="maximum number of training steps (default: 1000)")
    return p.parse_args()


# ---------------------------------------------------------------- data
def select_training_sentences(sentences):
    """Return the first N_SENTENCES sentences that belong to a training block."""
    selected = [s for s in sentences if s["block"] in TRAIN_BLOCKS][:N_SENTENCES]
    if len(selected) != N_SENTENCES:
        raise ValueError(f"found {len(selected)} training sentences, expected {N_SENTENCES}")
    return selected


# ---------------------------------------------------------------- training
def evaluate(model, inputs, input_lengths, references):
    """Decode the batch greedily. Return (CER, predictions) and leave the model in training mode."""
    model.eval()
    with torch.no_grad():
        log_probs = model(inputs)
    model.train()
    predictions = [greedy_decode(row, length) for row, length in zip(log_probs, input_lengths)]
    return cer(predictions, references), predictions


def train_model(model, inputs, labels, input_lengths, label_lengths, n_steps):
    """Train on one fixed batch. Return True as soon as the CER reaches GATE_A_CER, else False."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CTCLoss(blank=BLANK)
    references = [labels_to_text(row[:length]) for row, length in zip(labels, label_lengths)]
    start = time.time()

    model.train()
    for step in range(n_steps):
        optimizer.zero_grad()
        log_probs = model(inputs)
        # CTCLoss expects (time, batch, classes)
        loss = criterion(log_probs.transpose(0, 1), labels, input_lengths, label_lengths)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()

        if step % EVAL_EVERY == 0 or step == n_steps - 1:
            cer_value, predictions = evaluate(model, inputs, input_lengths, references)
            print("-" * 10)
            print(f"Step {step} ({time.time() - start:.0f} s)")
            print(f"Loss: {loss.item():.3f}")
            print(f"CER: {cer_value:.4f}")
            print(f"Predicted: {predictions[0]}")
            print(f"Reference: {references[0]}")
            if cer_value <= GATE_A_CER:
                return True
    return False


def main():
    args = parse_args()
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")

    sentences, _ = get_sentences(DEFAULT_SESSION)
    batch = make_batch(select_training_sentences(sentences))
    inputs, labels, input_lengths, label_lengths = [torch.from_numpy(a).to(device) for a in batch]

    torch.manual_seed(SEED)
    model = NeuralNetwork().to(device)

    passed = train_model(model, inputs, labels, input_lengths, label_lengths, args.steps)
    print("-" * 10)
    print(f"Gate A {'passed' if passed else 'not passed'} (CER <= {GATE_A_CER:.0%})")


if __name__ == "__main__":
    main()