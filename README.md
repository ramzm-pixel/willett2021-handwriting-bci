# Handwriting BCI: exploring the Willett et al. 2021 data

Working through the dataset of [Willett et al. 2021, *High-performance brain-to-text communication via handwriting*](https://www.nature.com/articles/s41586-021-03506-2) (Nature). The data are intracortical (192-electrode) recordings from participant T5 attempting to write single characters and sentences by hand.

This repository is a learning log: each step is a separate commit.

## Status and direction

**Done (Steps 1-4 below):** an analysis spike on one session of single-letter data. It shows that the neural patterns are character-specific, that they relate to pen trajectories, and that single trials can be decoded well above chance. It is not a reproduction of the paper's sentence decoder.

**Next: a modern reimplementation with ablations (planned; nothing in this section has been run yet).** The authors' pipeline (time warping, HMM labels, synthetic sentences, RNN training, inference, bigram language model, GPT-2 rescoring) is not practical on my hardware, which has no NVIDIA GPU. Instead of getting it running, I will write a fresh PyTorch pipeline that follows the paper's method, uses the authors' repo as a reference for details, and runs on a laptop or Colab. Their work is credited.

This is a *reimplementation*, not a strict reproduction. Every change from the paper is listed in the table below, and the comparison between the original choice and my replacement is the intended research content.

| Stage | Paper | Planned here | Status |
|---|---|---|---|
| Labels | HMM-generated alignments (included in the dataset, `RNNTrainingSteps/Step2_HMMLabels`) | Train on the authors' HMM labels, and also with CTC loss | planned |
| Sequence model | GRU | GRU in PyTorch, one session first, then multi-session | planned |
| Language model | Bigram LM, then GPT-2 rescoring | None first, then a small LM if it fits | planned |

**Planned ablations:**
- HMM labels vs CTC loss.
- Single-session vs pooled multi-session training, with per-session input handling (raw spike counts are not pooled across sessions because thresholds differ).

**Go/no-go first (about one week).** Load all sessions, count the usable training sentences per session (the dataset documentation reports 1,000 sentences in total), and train a small GRU to see whether it learns anything. If it clearly fails, the fallback is a different target (the Brain-to-Text '25 baseline), documented here rather than dropped silently.

**What counts as success:** a documented pipeline, character error rate on held-out sentences, and a sensible comparison, not matching the paper's reported number.

**Loader rules from the dataset documentation:** use `numTimeBinsPerSentence` (the sentence cube is padded past each sentence's end), drop trials flagged in `excludedSentences`, treat `>` as space and `~` as period in the prompts, ignore periods when computing CER, and never pool trials across sessions without per-session handling.

## Step 1: is the neural activity for a character reproducible?

`letter_split_half_test.py` asks whether the neural activity pattern for each character is consistent enough to be told apart from the other characters.

1. For each of the 31 characters, average the trials separately over the even- and odd-numbered trials and subtract the grand mean across characters.
2. Correlate every even-half pattern with every odd-half pattern (31 x 31 matrix, diagonal = same character).
3. Statistic = mean(diagonal) - mean(off-diagonal).
4. Shuffle the character labels of the trials, repeat, and compare (permutation test).

### Results (session `t5.2019.05.08`, 1000 shuffles)

| | |
|---|---|
| Within-letter (diagonal) mean r | 0.209 |
| Between-letter (off-diagonal) mean r | -0.022 |
| Real statistic (diagonal - off-diagonal) | 0.230 |
| Shuffled labels: mean / 95th percentile / max | 0.006 / 0.013 / 0.019 |
| p | 0.001 (the smallest possible with 1000 shuffles) |

All 201 time bins (delay period plus writing) and all 192 electrodes were used. 837 trials, 31 characters.

![split-half correlation](figures/split_half_correlation.png)
![permutation null](figures/permutation_null.png)

In the matrix, the letters x and y (and a/q/g) correlate with each other almost as strongly as with themselves.

Reading the result: the same character produces a measurably more similar pattern across independent halves of the trials than different characters do. The data carry character-specific structure.

Limits:
- One session, one participant.
- The test says the patterns are reproducible, not how accurately single trials could be decoded (Step 4 does that).
- The shuffled null is centered slightly above zero. This is expected: subtracting the grand mean pushes the off-diagonal correlations slightly negative. The null goes through the same pipeline, so the p-value is not affected.

## Step 2: which letters have the most similar neural patterns?

`rank_letter_pairs.py` reads the matrix saved by Step 1 (`results/split_half_correlations.csv`, no neural data needed) and ranks all 465 pairs of different letters. The similarity of a pair is the average of its two cross-half correlations, (even i vs odd j + even j vs odd i) / 2.

### Results

Most similar pairs:

| Rank | Pair | Similarity |
|---:|---|---:|
| 1 | x-y | 0.218 |
| 2 | g-q | 0.156 |
| 3 | a-q | 0.156 |
| 4 | d-o | 0.128 |
| 5 | greaterThan-y | 0.127 |
| 6 | n-r | 0.125 |
| 7 | c-s | 0.120 |
| 8 | b-p | 0.118 |
| 9 | tilde-u | 0.113 |
| 10 | greaterThan-x | 0.109 |

Least similar pairs (rank 465 is the least similar):

| Rank | Pair | Similarity |
|---:|---|---:|
| 461 | p-q | -0.141 |
| 462 | c-x | -0.143 |
| 463 | a-y | -0.145 |
| 464 | a-x | -0.147 |
| 465 | c-y | -0.150 |

![top pairs](figures/top_pairs.png)

The full ranking, with the two directional values and each letter's within-letter r, is in `results/pair_ranking.csv`.

Observations (by eye, not tested here):
- Many of the most similar pairs look alike when written and share strokes: x/y (y is like x with a shorter first stroke), a/q/g, n/r, b/p.
- p and q are near the bottom even though both are reliable letters (within-letter r about 0.20 and 0.22). A negative value means the two letters deviate from the average pattern in opposite directions. One hypothesis is that they are mirror images, so their horizontal pen movement is reversed. This has not been checked against the pen trajectories.

Limits:
- This comes from a single even/odd split of one session, so the order within the top ten is noisy. Do not read much into 3rd vs 5th place.
- There is no significance test per pair.
- Pairs that involve a letter with a low within-letter r (h, l) are less reliable.
- The off-diagonal values are shifted slightly negative by the grand-mean subtraction (see Step 1), so small negative values are not meaningful.

## Step 3: does neural similarity follow how the letters are written?

`trajectory_vs_neural.py` compares two letter-by-letter tables over the same 465 pairs:

- **S**, neural similarity, read from the Step 1 matrix (higher = more similar).
- **D**, trajectory distance, computed from `computerMouseTemplates.mat`, which holds a 2-D pen-velocity template for each character (lower = more similar).

Method:
1. Resample every template to 100 points and scale it to unit RMS speed, so duration and arbitrary units do not drive the distance.
2. D = dynamic time warping (DTW) distance between every pair of templates.
3. Spearman correlation between the 465 values of S and the 465 values of D. S is a similarity and D is a distance, so a relationship shows up as a **negative** correlation.
4. Mantel permutation test: shuffle the letter labels of D (10,000 times, rows and columns together) and see how often a correlation this negative appears. The letters are shuffled, not the pairs, because pairs that share a letter are not independent.

### Results (session `t5.2019.05.08`, neural side uses all 201 bins)

| Distance measure | Spearman rho | p (10,000 shuffles) | Length-bias check |
|---|---:|---|---:|
| DTW, unit RMS (default) | -0.49 | < 0.0001 | -0.04 |
| DTW, no RMS scaling | -0.38 | < 0.0001 | -0.25 |
| Frechet, unit RMS | -0.23 | < 0.0001 | -0.05 |

The length-bias check is the Spearman correlation between a pair's distance and the sum of the two original template lengths. It should be near 0. Without RMS scaling it is -0.25, so that variant is partly measuring template size or speed and is shown only as a check.

![neural and trajectory matrices](figures/neural_vs_trajectory_matrices.png)
![scatter](figures/neural_vs_trajectory_scatter.png)

Pairs at the top of one ranking tend to rank high in the other. With the default measure, the 10 most neurally similar pairs have an average trajectory rank of about 51 of 465, and the 10 closest-trajectory pairs have an average neural rank of about 43. With no relationship both would be near 233.

Reading the result: letters whose pen-velocity profiles are alike tend to have more similar neural patterns. The direction holds for all three distance measures and is significant in each. The size depends on the measure, from -0.23 to -0.49.

Limits:
- One session, one participant.
- The neural similarity is noisy (within-letter r is about 0.21), so the correlation understates any true relationship.
- Letters that share strokes also share starting direction, speed and stroke count. This analysis cannot say whether the neural similarity follows shape specifically or those other properties.
- The templates are mouse-drawn approximations of how letters are written, not T5's own imagined movements.
- Velocity-based distances treat mirror-image letters as far apart, because the sign of the horizontal velocity flips.
- The pair x-y has the highest neural similarity but a middling DTW rank (84) and a poor Frechet rank (434), so it is a clear exception.
- The neural similarity covers the whole trial, including the delay period before the go cue.

## Step 4: can single trials be decoded, and do the errors follow neural similarity?

`letter_classifier.py` trains a classifier to read out the character from one trial and then looks at which letters it confuses.

Method:
1. Features: the writing period (bins 50-150), averaged into 5 chunks of 20 bins per electrode and flattened, so one row per trial (837 x 960).
2. Model: standardize, then shrinkage LDA, fit inside every training fold. A PCA step (95% of the variance) between the two is available with `--use-pca`. It was the first version and scored lower, see below, so it is off by default.
3. Cross-validation: trial k of every letter is roughly the k-th pass through the alphabet (assumed, not verified), so each of the 5 test blocks is a contiguous range of that repetition index. Neighboring trials share slow drift and never sit on both sides of a split.
4. Chance level: shuffle the trial labels 1000 times and run the same cross-validation each time.
5. Confusion matrix from the pooled out-of-fold predictions (every trial is predicted once, by a model that never saw it), row-normalized.
6. Comparison with Step 1: symmetrize the confusion matrix, C = (cm + cm.T) / 2, and compute the Spearman correlation with the neural similarity S over the 465 pairs. Significance by a Mantel test (letter labels shuffled 10,000 times). Predicted direction: more similar letters are more confused, so rho > 0.

### Results (session `t5.2019.05.08`)

| | Without PCA (default) | With PCA (`--use-pca`) |
|---|---|---|
| Top-1 accuracy per fold (earliest to latest passes) | 0.839, 0.884, 0.919, 0.890, 0.855 | 0.723, 0.832, 0.866, 0.865, 0.753 |
| Mean top-1 accuracy (std over folds), chance 0.032 | **0.877** (0.028) | 0.808 (0.059) |
| Mean top-3 accuracy | 0.965 | 0.938 |
| Shuffled labels, 1000 shuffles: mean / 95th percentile / max | 0.028 / 0.039 / 0.051 | 0.028 / 0.038 / 0.050 |
| p | 0.001 (the smallest possible with 1000 shuffles) | 0.001 |
| Spearman rho, confusion vs neural similarity (Mantel p, 10,000 shuffles) | 0.39 (0.0001) | 0.41 (0.0001) |
| Pairs with any confusion | 61 of 465 | 73 of 465 |
| Run time (1000 shuffles, 4 cores) | about 116 min | about 43 min |

Every real fold is far above the best of the 1000 shuffled runs, in both versions. Top-3 accuracy is much higher than top-1, so many errors are near misses.

Dropping PCA helps in every fold (by 0.025 to 0.116, mean 0.07) and for 21 of 31 letters (8 are unchanged, j and d are one trial worse). A possible reason, not tested: the PCA step keeps the highest-variance directions, which may be dominated by drift rather than by letter identity, and drops low-variance directions that separate letters. Shrinkage LDA already regularizes the 960 features on its own.

The choice to drop PCA was made after seeing the with-PCA scores. It is one comparison between two settings, so the selection effect should be small, but 0.877 is still a selected result and slightly optimistic. The window and the chunking were fixed before any score was seen and have not been tuned. A clean estimate needs another session (see Next steps).

![confusion matrix](figures/confusion_matrix.png)

Per letter (the diagonal of `results/confusion_matrix.csv`): t, tilde, u and v are always correct, and h (0.67), b, n, y (0.70) and l (0.74) are the weakest. Each letter has 27 trials, so one trial is 0.037. The with-PCA matrix and pair table are saved with the suffix `_pca`.

Most confused pairs without PCA (symmetrized, from `results/confusion_pairs.csv`), with the Step 2 neural-similarity rank of the same pair:

| Rank | Pair | Confusion | Step 2 rank (of 465) |
|---:|---|---:|---:|
| 1 | h-n | 0.167 | 23 |
| 2 | x-y | 0.130 | 1 |
| 3 | n-r | 0.111 | 6 |
| 4 | a-q | 0.093 | 3 |
| 5 | b-p | 0.093 | 8 |
| 6 | h-l | 0.093 | 130 |
| 7 | c-o | 0.056 | 20 |
| 8 | comma-j | 0.056 | 153 |
| 9 | a-c | 0.037 | 14 |
| 10 | apostrophe-questionMark | 0.037 | 75 |

Only 61 of the 465 pairs have any confusion at all, and the scores take few distinct values, so there are many ties. Ranks 9-14 are tied at 0.037, so the cut at ten is arbitrary.

Comparison with neural similarity: Spearman rho = 0.39 between S and C, Mantel p = 0.0001 (10,000 shuffles, one-sided in the predicted direction; the two-sided p is the same, and 0.0001 is the smallest possible). Nine of the ten most neurally similar pairs in Step 2 have at least one confusion (tilde-u is the exception), and four of Step 2's top eight (x-y, a-q, n-r, b-p) are among the ten most confused. The slightly lower rho than with PCA (0.41) is not a meaningful difference: with fewer errors, fewer pairs carry any information.

Reading the result: single trials can be decoded well above chance from one session, and the mistakes are not random. The letters the classifier mixes up tend to be the ones whose average patterns were already similar in Step 1. The confusion structure does not depend on the PCA choice: the six most confused pairs are the same set in both versions, and the pair-level confusion scores of the two versions have a Spearman correlation of 0.66.

Observations (not tested):
- The two outer folds score lowest in both versions, but the gap to the middle folds shrinks from 0.12 with PCA to 0.05 without. This fits slow drift: a middle block has training trials on both sides in time, an outer block only on one side.
- h-n and h-l have low neural similarity in Step 2 (rank 23 and 130) and both involve h, the letter with the lowest within-letter r in Step 2. Their errors may reflect a noisy pattern rather than a similar one.
- p-q has no confusions, but so do 403 other pairs, so this says nothing about the mirror-image idea from Step 2.

Limits:
- One session, one participant, 27 trials per letter. Each test block has only 5-6 trials per letter, and the fold-to-fold std is 0.03.
- A single trial is worth 0.037 in the confusion matrix, so pair scores of 1-2 trials are weak evidence.
- Contiguous folds reduce the effect of drift but do not remove it, and "trial k is the k-th pass" has not been checked.
- S and C come from the same recording, so agreement is a consistency check, not an independent confirmation. S uses all 201 bins (including the delay period) and the classifier uses bins 50-150.
- These are isolated, cued characters, not sentences, and the accuracy has not been compared with the one reported in the paper.

## Run

Download the dataset from Dryad (see the paper's data availability statement; about 1.4 GB), unzip it into `data/` so that these files exist:

```
data/handwritingBCIData/Datasets/t5.2019.05.08/singleLetters.mat
data/handwritingBCIData/Datasets/computerMouseTemplates.mat
```

```bash
pip install -r requirements.txt

# Step 1
python letter_split_half_test.py                 # defaults: 1000 shuffles, seed 47
python letter_split_half_test.py --n-perm 5000   # smaller p-value floor

# Step 2 (needs the CSV from Step 1)
python rank_letter_pairs.py                      # top 15 and bottom 5
python rank_letter_pairs.py --top 20 --bottom 10 --pair x y

# Step 3 (needs the CSV from Step 1)
python trajectory_vs_neural.py                   # DTW, unit RMS, 10,000 shuffles
python trajectory_vs_neural.py --measure frechet
python trajectory_vs_neural.py --no-rms

# Step 4 (needs the data and the CSV from Step 1)
python letter_classifier.py                      # shrinkage LDA, 1000 accuracy shuffles (about 2 h on 4 cores), 10,000 Mantel shuffles
python letter_classifier.py --n-perm-cv 100      # quick run
python letter_classifier.py --skip-perm-test     # no accuracy null
python letter_classifier.py --use-pca            # with the PCA step (about 45 min), outputs get the suffix _pca
```

Helpers used by more than one script (reading the matrix, the Mantel test, the key names in the .mat file) are in `common.py`.

Outputs: `figures/split_half_correlation.png`, `figures/permutation_null.png`, `results/split_half_correlations.csv` (the 31 x 31 matrix with letter labels), `results/pair_ranking.csv`, `figures/top_pairs.png`, `figures/neural_vs_trajectory_matrices.png`, `figures/neural_vs_trajectory_scatter.png`, `figures/confusion_matrix.png`, `results/confusion_matrix.csv` (31 x 31, rows = true letter, row-normalized), `results/confusion_pairs.csv` (all 465 pairs ranked by confusion), and the same files with the suffix `_pca` for the with-PCA run. The data folder is git-ignored. Each Step 3 run overwrites the two Step 3 figures, so the committed figures come from the default run.

## Next steps

- Check whether the effects hold across session blocks, and across other sessions (analyzed separately, not pooled).
- Check the p/q mirror-image idea against the pen trajectories (the classifier cannot help here, see Step 4).
- Run the go/no-go for the PyTorch reimplementation (see "Status and direction" at the top), then build it in stages: preprocessing, single-session GRU with greedy decoding and CER, optional language model.
- Compute the closed-loop decoder's CER from `rnn_decodedText` in `sentences.mat` against the reference text, as a baseline on the same trials.