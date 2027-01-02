"""GRU that maps neural activity to per-time-step character log-probabilities, for CTC training.

The model is a 2-layer unidirectional GRU (512 units) followed by a linear layer with one output
per label: the CTC blank plus the 31 characters in labels.py.

    input   (batch, time, 192)
    output  (batch, time, 32), log-probabilities

Run as a script to check an untrained model on one batch of real sentences
  1. Count the parameters.
  2. The probabilities of every time step sum to 1.
  3. Padding does not leak: the shortest sentence gives the same output alone as inside the batch.

Usage
    python model.py
    python model.py --session t5.2019.11.25 --n-sentences 16
Needs: numpy, scipy, torch.
"""
import argparse

import torch
from torch import nn

from batching import make_batch
from common import DEFAULT_SESSION
from labels import LETTERS
from load_sentences import get_sentences

N_ELECTRODES = 192
HIDDEN_SIZE = 512
N_LAYERS = 2
N_CLASSES = len(LETTERS) + 1  # characters plus the CTC blank
TOLERANCE = 1e-5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default=DEFAULT_SESSION, help="recording session to take sentences from")
    p.add_argument("--n-sentences", type=int, default=8, help="batch size (default: 8)")
    return p.parse_args()


# ---------------------------------------------------------------- model
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(N_ELECTRODES, HIDDEN_SIZE, num_layers=N_LAYERS, batch_first=True)
        self.linear = nn.Linear(HIDDEN_SIZE, N_CLASSES)

    def forward(self, x):
        """(batch, time, electrodes) -> (batch, time, classes) log-probabilities."""
        output, _ = self.gru(x)
        return self.linear(output).log_softmax(dim=-1)


# ---------------------------------------------------------------- checking
def check_sums(log_probs):
    """Raise if any time step's probabilities do not sum to 1. Return the largest deviation."""
    deviation = (1 - log_probs.exp().sum(-1)).abs().max().item()
    if deviation > TOLERANCE:
        raise ValueError(f"probabilities do not sum to 1 (largest deviation {deviation:.2e})")
    return deviation


def check_no_leak(model, inputs, input_lengths, log_probs):
    """Raise if the shortest sentence gives a different output alone than inside the batch."""
    i = int(input_lengths.argmin())
    length = int(input_lengths[i])
    alone = model(inputs[i:i + 1, :length])
    if not torch.allclose(alone, log_probs[i:i + 1, :length], atol=TOLERANCE):
        raise ValueError(f"output of sentence {i} changes when it is padded in a batch")


def main():
    args = parse_args()
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")

    sentences, _ = get_sentences(args.session)
    inputs, _, input_lengths, _ = make_batch(sentences[:args.n_sentences])
    inputs = torch.from_numpy(inputs).to(device)

    model = NeuralNetwork().to(device)
    model.eval()
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    with torch.no_grad():
        log_probs = model(inputs)
        print(f"output: {tuple(log_probs.shape)}")
        print(f"Largest deviation of a probability sum from 1: {check_sums(log_probs):.2e}")
        check_no_leak(model, inputs, input_lengths, log_probs)
    print("Padding does not leak into the output.")


if __name__ == "__main__":
    main()