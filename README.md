# Handwriting BCI: exploring the Willett et al. 2021 data

Working through the dataset of [Willett et al. 2021, *High-performance brain-to-text communication via handwriting*](https://www.nature.com/articles/s41586-021-03506-2) (Nature). The data are intracortical (192-electrode) recordings from participant T5 attempting to write single characters and sentences by hand.

This repository is a learning log: each step is a separate commit.

## Status and direction

**Done (Steps 1-11 below):** an analysis spike on the single-letter data (Steps 1-4 on one session, Step 5 on ten sessions, analyzed separately), a loader for the sentence data (Step 6), and the label encoding (Step 7), batching (Step 8), model definition (Step 9) decoding and scoring (Step 10) and a first training run (Step 11) for the sequence model. The spike shows that the neural patterns are character-specific, that they relate to pen trajectories, that single trials can be decoded well above chance, and that these effects hold across sessions. It is not a reproduction of the paper's sentence decoder, and the only sentence model trained so far has memorized 8 sentences (Step 11), which says nothing about generalization.

**Next: a modern reimplementation with ablations (in progress; data loading, label encoding, batching, the model, decoding and the memorization check are done).** The authors' pipeline (time warping, HMM labels, synthetic sentences, RNN training, inference, bigram language model, GPT-2 rescoring) is not practical on my hardware, which has no NVIDIA GPU. Instead of getting it running, I will write a fresh PyTorch pipeline that follows the paper's method, uses the authors' repo as a reference for details, and runs on a laptop or Colab. Their work is credited.

This is a *reimplementation*, not a strict reproduction. Every change from the paper is listed in the table below, and the comparison between the original choice and my replacement is the intended research content.

| Stage | Paper | Planned here | Status |
|---|---|---|---|
| Labels | HMM-generated alignments (included in the dataset, `RNNTrainingSteps/Step2_HMMLabels`) | Train on the authors' HMM labels, and also with CTC loss | planned |
| Sequence model | GRU | GRU in PyTorch, one session first, then multi-session | memorizes 8 sentences (Gate A); not yet tested on held-out data |
| Language model | Bigram LM, then GPT-2 rescoring | None first, then a small LM if it fits | planned |

**Planned ablations:**
- HMM labels vs CTC loss.
- Single-session vs pooled multi-session training, with per-session input handling (raw spike counts are not pooled across sessions because thresholds differ).

**Go/no-go first (about one week).** Loading the sentences and counting them is done (Step 6). The pass criteria are below; Gate A is passed (Step 11); what remains is Gate B, whether the GRU learns anything that carries over to held-out sentences. If it clearly fails, the fallback is a different target (the Brain-to-Text '25 baseline), documented here rather than dropped silently.

### Go/no-go criteria (set before any training code)

- **Data:** session `t5.2019.05.08`. Train: blocks 6, 8, 10, 14, 18, 22, 24 (70 sentences). Validation: block 16 (9). Test: blocks 12, 20 (20).
- **Metric:** CER = total edit distance / total reference characters, with periods removed from both prediction and reference. Spaces count.
- **Tuning:** settings and checkpoints are chosen on validation only. Test is run once, at the end.
- **Gate A (the code works):** memorize 8 training sentences, no regularization, CER <= 5% with greedy decoding.
- **Gate B (it learns from the neural data):** real model vs a control whose training texts are swapped between sentences of similar length; same settings, 3 seeds each. Pass if the worst real seed beats the best control seed and mean test CER is at least 10 points lower.
- **Deadline:** 8 January 2027. If A passes and B fails, up to three extra days of fixes on validation, then a second session or the fallback.
- **Reporting:** any rerun after seeing test results is labeled as such.

**What counts as success:** a documented pipeline, character error rate on held-out sentences, and a sensible comparison, not matching the paper's reported number.

**Loader rules from the dataset documentation:** use `numTimeBinsPerSentence` (the sentence cube is padded past each sentence's end), drop sentences flagged in `excludedSentences`, use `intendedText` as the label (`>` is a space and `~` is a period; the documentation says periods were removed from `intendedText`, but some `~` remain, so convert them, and ignore periods when computing CER), and never pool trials across sessions without per-session handling.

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

![split-half correlation](figures/t5.2019.05.08/split_half_correlation.png)
![permutation null](figures/t5.2019.05.08/permutation_null.png)

In the matrix, the letters x and y (and a/q/g) correlate with each other almost as strongly as with themselves.

Reading the result: the same character produces a measurably more similar pattern across independent halves of the trials than different characters do. The data carry character-specific structure.

Limits:
- One session, one participant.
- The test says the patterns are reproducible, not how accurately single trials could be decoded (Step 4 does that).
- The within-letter r depends on the number of trials per half (27 trials per letter in this session). Step 5 shows that the other sessions, with 10, have a lower value, which is mostly this effect.
- The shuffled null is centered slightly above zero. This is expected: subtracting the grand mean pushes the off-diagonal correlations slightly negative. The null goes through the same pipeline, so the p-value is not affected.

## Step 2: which letters have the most similar neural patterns?

`rank_letter_pairs.py` reads the matrix saved by Step 1 (`results/<session>/split_half_correlations.csv`, no neural data needed) and ranks all 465 pairs of different letters. The similarity of a pair is the average of its two cross-half correlations, (even i vs odd j + even j vs odd i) / 2.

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

![top pairs](figures/t5.2019.05.08/top_pairs.png)

The full ranking, with the two directional values and each letter's within-letter r, is in `results/<session>/pair_ranking.csv`.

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

![neural and trajectory matrices](figures/t5.2019.05.08/neural_vs_trajectory_matrices.png)
![scatter](figures/t5.2019.05.08/neural_vs_trajectory_scatter.png)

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
| Run time (1000 shuffles, 4 threads) | about 116 min | about 43 min |

Every real fold is far above the best of the 1000 shuffled runs, in both versions. Top-3 accuracy is much higher than top-1, so many errors are near misses.

Dropping PCA helps in every fold (by 0.025 to 0.116, mean 0.07) and for 21 of 31 letters (8 are unchanged, j and d are one trial worse). A possible reason, not tested: the PCA step keeps the highest-variance directions, which may be dominated by drift rather than by letter identity, and drops low-variance directions that separate letters. Shrinkage LDA already regularizes the 960 features on its own.

The choice to drop PCA was made after seeing the with-PCA scores. It is one comparison between two settings, so the selection effect should be small, but 0.877 is still a selected result and slightly optimistic. The window and the chunking were fixed before any score was seen and have not been tuned. The drop-PCA choice was checked on nine more sessions in Step 5: no PCA is better in all of them.

![confusion matrix](figures/t5.2019.05.08/confusion_matrix.png)

Per letter (the diagonal of `results/<session>/confusion_matrix.csv`): t, tilde, u and v are always correct, and h (0.67), b, n, y (0.70) and l (0.74) are the weakest. Each letter has 27 trials, so one trial is 0.037. The with-PCA matrix and pair table are saved with the suffix `_pca`.

Most confused pairs without PCA (symmetrized, from `results/<session>/confusion_pairs.csv`), with the Step 2 neural-similarity rank of the same pair:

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
- h-n and h-l rank 23 and 130 in Step 2, and both involve h, the letter with the lowest within-letter r in Step 2. Step 5 separates them: over ten sessions h-n rises to rank 11 of 465 and is confused in 9 of 10 sessions, so it looks like real similarity. h-l stays at rank 135 and is confused in only 2 of 10, so its errors in this session are more likely noise.
- p-q has no confusions, but so do 403 other pairs, so this says nothing about the mirror-image idea from Step 2.

Limits:
- One session, one participant, 27 trials per letter. Each test block has only 5-6 trials per letter, and the fold-to-fold std is 0.03.
- A single trial is worth 0.037 in the confusion matrix, so pair scores of 1-2 trials are weak evidence.
- Contiguous folds reduce the effect of drift but do not remove it, and "trial k is the k-th pass" has not been checked.
- S and C come from the same recording, so agreement is a consistency check, not an independent confirmation. S uses all 201 bins (including the delay period) and the classifier uses bins 50-150.
- These are isolated, cued characters, not sentences, and the accuracy has not been compared with the one reported in the paper.

## Step 5: do the effects hold in other sessions?

Steps 1-4 used one session (`t5.2019.05.08`). This step runs Steps 1-4 on nine more single-letter sessions (2019-11-25 to 2020-01-15) and compares them. Sessions are analyzed separately, never pooled at the trial level.

**The trial counts differ.** `t5.2019.05.08` has 27 trials per letter. The nine new sessions have 10 each. The number of trials changes the noise in every statistic below, so all of them are reported next to the trial count, and the main comparisons are repeated on the 10-trial sessions only.

`cross_session_summary.py` reads only the CSVs the other scripts already wrote to `results/<session>/` (no neural data). It does the following:

1. Infers trials per letter from the confusion matrix (every entry is a count divided by n).
2. Per session: within-letter split-half r, accuracy with and without PCA, Spearman rho between neural similarity S and confusion C, and a **held-out rho**: C of one session against the consensus S of the *other* sessions. Held-out rho removes the shared-recording noise that makes same-session agreement look better.
3. Within-letter r is also projected to a common 10 trials with the Spearman-Brown formula (approximate; each half holds n/2 trials), so a 27-trial session can be compared with 10-trial ones.
4. Pairwise agreement between sessions: Spearman correlation of S with S and of C with C over the 465 pairs, with a Mantel test, grouped by trial-count combination.
5. Consensus S: z-score each session's pair values, then average (equal weights, and weighted by trials per letter). Checked by leave-one-out and by random half-vs-half splits of the sessions.
6. Everything is summarized three ways: mean, trial-weighted mean and median/IQR, for **all 10 sessions** and for **the nine 10-trial sessions only**.

### Results (10 sessions: one with 27 trials per letter, nine with 10)

| | All 10 sessions | 10-trial sessions only (9) |
|---|---:|---:|
| Top-1 accuracy, no PCA (mean), chance 0.032 | 0.867 | 0.866 |
| No PCA better than PCA | 10 of 10 sessions | 9 of 9 |
| Within-letter r projected to 10 trials (mean) | 0.080 | 0.079 |
| Held-out rho, C vs consensus S of the other sessions (mean; range) | 0.280 (0.236-0.353) | 0.274 (0.230-0.348) |
| Same-session rho, S vs C (mean) | 0.290 | 0.279 |
| S vs S agreement between sessions (mean; range) | 0.702 (0.384-0.888) | 0.703 |
| C vs C agreement between sessions (mean; range) | 0.315 (0.124-0.510) | 0.317 |
| Consensus S vs DTW trajectory distance (Spearman rho) | -0.47 | not run |

![session agreement](figures/cross_session/session_agreement.png)
![per-letter accuracy](figures/cross_session/per_letter_accuracy.png)

What holds across sessions:
- **Letters are decodable in every session.** The lowest accuracy is 0.806 (`t5.2020.01.06`).
- **Dropping PCA helps in every session** (mean +0.039 over 10 sessions, +0.035 over the nine). This was the choice made after seeing one session's scores (see Step 4); it is now confirmed on data that did not influence it.
- **The neural similarity pattern is shared across sessions.** S vs S between two sessions averages 0.70, and every one of the 45 session pairs is significant, including after a Bonferroni correction (threshold 0.05 / 45, about 0.0011). A consensus built from five sessions agrees with one built from the other five at 0.92 (0.90 for 4 vs 4 using only 10-trial sessions). Leave-one-out: each session against the consensus of the other nine averages 0.82 (lowest 0.60, `t5.2020.01.15`).
- **Neural similarity is positively related to confusions in every session.** Held-out rho is 0.24-0.35, and nearly as large as the same-session value (0.279 vs 0.274 on the 10-trial sessions), so the Step 4 result was not an artifact of S and C coming from the same recording.
- **Trial weighting changes almost nothing.** The equal-weight and trial-weighted consensus correlate at 0.996 and share 14 of their top 15 pairs. Weighted vs unweighted mean held-out rho: 0.284 vs 0.280.
- **Step 3 across sessions:** rho between neural similarity and DTW trajectory distance is -0.32 to -0.44 in the nine new sessions (all significant), against -0.49 in `t5.2019.05.08`.

**Consensus trajectory comparison.** Using the ten-session consensus matrix, rho between neural similarity and DTW trajectory distance is -0.47 (p = 0.0001, 10,000 shuffles; length-bias check -0.04). This uses the same recordings as the per-session runs, so it is a less noisy estimate, not independent confirmation. The 10 closest-trajectory pairs have an average neural rank of about 31 of 465. The 10 most neurally similar pairs have a median trajectory rank of 47, with one clear exception: apostrophe-comma is 4th neurally but 395th in trajectory distance. The reason has not been checked.

![consensus scatter](figures/cross_session/neural_vs_trajectory_scatter.png)

What does not carry over, or needs care:
- **The 05.08 within-letter r of 0.209 (Step 1) is mostly a trial-count effect.** Projected to 10 trials it is 0.089, inside the range of the other sessions (0.058-0.098, projected). Its accuracy (0.877) is also not better than the others. Its agreement with other sessions is the same as between two 10-trial sessions (S 0.701 vs 0.703, C 0.309 vs 0.317). So 05.08 is not a special session; the Step 1 value should not be compared with the others without the projection.
- **rho mostly tracks the number of errors.** Sessions with fewer confused pairs have lower rho (rank correlation about 0.8 over 10 sessions, computed by hand on ten points, so tentative). The most accurate session (12.18, 20 confused pairs) has the lowest held-out rho (0.236); the least accurate (01.06, 44 confused pairs) has 0.353. Differences between sessions in rho therefore say little about the strength of the relationship. Treat 0.24-0.35 as one range.
- **C vs C is much weaker than S vs S** (0.32 vs 0.70) because confusion matrices are sparse (about 40 errors per 10-trial session). The two weakest C vs C pairs (`t5.2020.01.15` with `t5.2019.11.25`, p = 0.0022, and with `t5.2020.01.08`, p = 0.0062) would not pass the Bonferroni threshold. Since C is this unreliable between sessions, the Spearman correlation between S and C cannot be much higher than about the square root of 0.31, i.e. 0.56 (rough, back-of-envelope); the 0.28 reached is about half of that.
- **Drift is present but not smooth.** S agreement falls with the gap in days (Spearman -0.43 over all pairs, -0.56 over the 36 pairs of 10-trial sessions; descriptive, no p-value because session pairs share sessions). But 05.08, more than 200 days away, agrees with the December sessions about as well as the December sessions agree with each other, and the January sessions agree less with each other than with December. `t5.2020.01.15` is the weakest session in both S and C and this is not explained by low within-letter r. The cause is unknown.
- **Per-letter accuracy:** `q` (0.675), apostrophe (0.70), comma (0.72), `n`, `l` and `x` are the weakest; tilde (0.99), questionMark, `z`, `i` and `t` the strongest. A single 10-trial session has a chance noise of about +-0.14 per letter, so only the pattern averaged over sessions means anything.

Pairs that are stable across sessions (from `pair_stability.csv`):
- `g-q`, `b-p` and `a-q` are in the 15 most neurally similar pairs in 10 of 10 sessions.
- apostrophe-comma is in the top 15 in 8 of 10 sessions and has the highest mean confusion (0.167).
- `h-n` is confused in 9 of 10 sessions (mean confusion 0.087) and is the 11th most neurally similar pair of 465 in the consensus, so its confusions fit real similarity. It is in a single session's top 15 in only 3 of 10 (mean session rank 20), because the pair sits just below the cut in most sessions. `h-l`, the other frequent confusion in Step 4, is different: consensus rank 135 and confused in only 2 of 10 sessions, so its 05.08 confusions look session-specific.
- `e-z` is among the 5 most neurally similar pairs in 9 of 10 sessions but confused in only 1. `k-m` and `t-z` are similar but never confused. So similarity does not imply confusion; S uses all 201 bins and the mean pattern, the classifier uses bins 50-150 and can use low-variance directions (a hypothesis, not tested).
- **`x-y` is not stable.** It is the most neurally similar pair in the first five sessions (05.08, 11.25, 12.09, 12.11, 12.18), absent from the top 15 in the last five, and confused in the first six sessions but in none of the last four. Its mean rank over sessions is 87 of 465, a bimodal mean. Step 1-4 on 05.08 stressed x-y; that is one half of the story. This is a pair-specific change over time with an unknown cause.

Limits:
- Ten sessions from one participant. Nothing here says the patterns generalize to other people.
- Nine of the ten sessions have only 10 trials per letter, so each single-session statistic is noisy; the cross-session summary is what carries the weight.
- The sessions are not independent samples. They share the participant, the arrays and the task, and neighboring days are more alike than distant ones.
- Trial counts are inferred from the confusion matrices. They can be overridden with `--trials SESSION=N` (the script printed 27 and 10 x 9, as expected).
- The "agreement with the consensus" values quoted without "leave-one-out" or "held-out" include the session itself in the consensus, which flatters them. The leave-one-out and held-out values leave it out and are the ones to quote.
- The weaker-than-expected C vs C agreement and the rho-versus-errors relationship are descriptive. I did not test them against alternatives.

## Step 6: loading and normalizing the sentence data

`load_sentences.py` reads `sentences.mat` for every session and prepares it for the sequence model.

1. Drop the sentences flagged in `excludedSentences`.
2. Trim each sentence to `numTimeBinsPerSentence`.
3. Subtract, per electrode, the mean of the block the sentence was recorded in.
4. Divide, per electrode, by the standard deviation of the whole session, computed after step 3.

Steps 3 and 4 follow the approach the dataset documentation describes for the single letters (a mean per block, one standard deviation per electrode), with both computed from the sentence data itself.

The label is `intendedText`, not `sentencePrompt`: the prompts contain `#` pause marks and, in the free-answer blocks, questions, neither of which T5 wrote. In the label, `>` is replaced by a space and `~` by a period. The dataset documentation says all periods were removed from `intendedText`, but `~` is still present in the files, so periods have to be ignored explicitly when computing CER.

### Results

| Session | Usable / recorded sentences | Mean sentence length (s) |
|---|---:|---:|
| `t5.2019.05.08` | 99 / 102 | 52.1 |
| `t5.2019.11.25` | 80 / 84 | 55.6 |
| `t5.2019.12.09` | 83 / 84 | 55.9 |
| `t5.2019.12.11` | 82 / 84 | 50.3 |
| `t5.2019.12.18` | 84 / 84 | 45.6 |
| `t5.2019.12.20` | 84 / 84 | 41.8 |
| `t5.2020.01.06` | 77 / 84 | 37.0 |
| `t5.2020.01.08` | 83 / 84 | 38.7 |
| `t5.2020.01.13` | 146 / 155 | 19.0 |
| `t5.2020.01.15` | 149 / 155 | 22.5 |
| **Total** | **967 / 1000** | |

The 33 excluded sentences match the number in the dataset documentation. That is about 10.5 hours of usable sentence data. No session has an electrode with zero standard deviation, and in every session each block is one unbroken run of sentences.

Limits:
- The block means and session standard deviation use every kept sentence, including ones that may later be held out. They use no labels, but a strict test on unseen blocks would have to account for this.
- For the free-answer sentences, `intendedText` is only approximate (the documentation says it was reconstructed with T5, and spelling may differ), which affects CER on those sentences.
- No smoothing or other preprocessing is applied.

## Step 7: turning sentences into labels

`labels.py` converts each sentence's text into the list of integers the sequence model is trained on, and back.

- The vocabulary is fixed in the code: `a`-`z`, `.`, `,`, `'`, `?` and space, 31 characters numbered 1-31 in that order.
- Label 0 is reserved for the CTC blank, so the model has 32 outputs.
- An unknown character raises an error instead of being skipped.

Run as a script, it checks for every sentence that converting to labels and back returns the original text.

## Step 8: building batches for CTC

`batching.py` turns a list of sentences into the four arrays CTC training needs.

1. Average every 2 time bins of the normalized activity (10 ms to 20 ms, the bin size given in the paper's preprint). A leftover last bin is dropped.
2. Convert each text to labels (Step 7).
3. Pad the activity and the labels with zeros to the longest in the batch.
4. Return both, with the true length of every input (after averaging) and of every label sequence, so that the loss can ignore the padding.

No smoothing is applied.

## Step 9: the sequence model

`model.py` defines the network that reads a batch of neural activity and outputs, at every time step, a log-probability for each of the 32 labels (31 characters and the CTC blank).

- A 2-layer unidirectional GRU with 512 units, then a linear layer and a log-softmax. 2,676,768 parameters.
- The layer count and size match the defaults in the authors' code (`charSeqRNN.py`). Unlike theirs, both layers run at the 20 ms rate (their second layer runs every 5th step, 100 ms), and there is no per-day input layer.
- No dropout or other regularization yet, since Gate A asks for plain memorization.
- The GRU only looks backward, so the zeros padded after a sentence cannot change its output.

Run as a script, it checks an untrained model on 8 real sentences: the probabilities at every time step sum to 1, and the shortest sentence gives the same output alone as inside the padded batch.

Training is in Step 11.

## Step 10: decoding and scoring

`decode.py` turns the model's output into text and scores it.

- Greedy decoding: take the most probable label at each time step up to the sentence's true length, collapse repeats, then remove blanks.
- CER: total edit distance divided by total reference characters, with periods removed from both sides, as set in the go/no-go criteria.

Run as a script, it checks both functions on small known cases, then scores an untrained model on 8 real sentences. That CER is far above 1 (about 17.6 in one run, which had no fixed seed) because random outputs change label very often, so the decoded strings are much longer than the references. It is a check that the pipeline runs, not a decoding result.

## Step 11: can the model memorize 8 sentences? (Gate A)

`train.py` trains the Step 9 model on one fixed batch of 8 sentences from the training blocks of session `t5.2019.05.08`, and scores it on the same sentences. This tests the code, not the decoder: if the data, labels, model, loss and decoding work together, a model this size should be able to memorize 8 sentences.

- CTC loss, Adam with learning rate 0.001, gradient norm clipped to 10, seed 47.
- No regularization and no smoothing, and the same batch at every step.
- Every 50 steps the batch is decoded greedily and scored. The run stops once the CER is 5% or lower (at most 1000 steps).

### Results

| Step | CTC loss | CER | First sentence, decoded |
|---:|---:|---:|---|
| 0 | 165.106 | 1.399 | (mostly `h` and spaces) |
| 50 | 2.935 | 0.981 | `ha` |
| 100 | 2.299 | 0.895 | `thanks` |
| 200 | 0.818 | 0.526 | `thanks so mny` |
| 300 | 0.315 | 0.173 | `thanks so muh hney.` |
| 350 | 0.063 | 0.050 | `thanks so muh honey.` |

The reference is `thanks so much, honey.`

**Gate A passed:** CER 5.0% at step 350 (steps are counted from 0). The run took 6062 s (about 101 minutes, roughly 17 s per step) on the CPU of a laptop (Dell Latitude 5480: Intel Core i7-7600U, 2 cores / 4 threads; 8 GB RAM; integrated Intel HD Graphics 620; Windows).

Limits:
- Training and scoring use the same 8 sentences, so this is memorization. It is not evidence that the model reads anything from the neural data that would carry over to new sentences. That is the question for Gate B.
- One seed, one run.
- The loss in each row is from the forward pass before that step's weight update, and the CER is computed after it.

## Run

Download the dataset from Dryad (see the paper's data availability statement; about 1.4 GB), unzip it into `data/` so that these files exist:

```
data/handwritingBCIData/Datasets/<session>/singleLetters.mat      (one per session you analyze)
data/handwritingBCIData/Datasets/<session>/sentences.mat          (Step 6)
data/handwritingBCIData/Datasets/computerMouseTemplates.mat
```

The scripts for Steps 1-4 take `--session` (default `t5.2019.05.08`). The neural data is read from `data/handwritingBCIData/Datasets/<session>/singleLetters.mat`, tables are written to `results/<session>/` and figures to `figures/<session>/`. `--data`, `--matrix`, `--outdir` and `--figdir` override these paths. `load_sentences.py` takes `--sessions` (default: all ten) and writes no files.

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

# Any step on another session (run the steps in order for each session)
python letter_split_half_test.py --session t5.2019.11.25

# Step 4 (needs the data and the CSV from Step 1)
python letter_classifier.py                      # shrinkage LDA, 1000 accuracy shuffles (about 2 h on 4 threads), 10,000 Mantel shuffles
python letter_classifier.py --n-perm-cv 100      # quick run
python letter_classifier.py --skip-perm-test     # no accuracy null
python letter_classifier.py --use-pca            # with the PCA step (about 45 min), outputs get the suffix _pca

# Step 5 (needs results/<session>/ for every session; no neural data)
python cross_session_summary.py                  # all sessions found under results/t5.*
python cross_session_summary.py --exclude t5.2019.05.08     # without one session
python cross_session_summary.py --trials t5.2019.05.08=27   # override an inferred trial count
python trajectory_vs_neural.py --matrix results/cross_session/consensus_split_half_correlations.csv --figdir figures/cross_session

# Step 6 (needs sentences.mat for each session)
python load_sentences.py                         # counts and mean length for all sessions
python load_sentences.py --sessions t5.2019.05.08 --print-sentences

# Step 7 (needs sentences.mat for each session)
python labels.py                                 # round-trip check on all sessions

# Step 8 (needs sentences.mat for the session)
python batching.py                               # builds and checks a batch of 8 sentences

# Step 9 (needs sentences.mat for the session)
python model.py                                  # checks an untrained model on 8 sentences

# Step 10 (needs sentences.mat for the session)
python decode.py                                 # known cases, then CER of an untrained model

# Step 11 (needs sentences.mat for t5.2019.05.08)
python train.py                                  # Gate A, up to 1000 steps (about 100 min on a laptop CPU)
python train.py --steps 100                      # shorter run, for timing
```

Helpers used by more than one script (reading the matrix, the Mantel test, the key names in the .mat file) are in `common.py`.

Outputs, per session (`<session>` = for example `t5.2019.05.08`): `figures/<session>/split_half_correlation.png`, `permutation_null.png`, `top_pairs.png`, `neural_vs_trajectory_matrices.png`, `neural_vs_trajectory_scatter.png`, `confusion_matrix.png`, and `results/<session>/split_half_correlations.csv` (the 31 x 31 matrix with letter labels), `pair_ranking.csv`, `confusion_matrix.csv` (31 x 31, rows = true letter, row-normalized), `confusion_pairs.csv` (all 465 pairs ranked by confusion), and the same confusion files with the suffix `_pca` for the with-PCA run. Step 5 writes to `results/cross_session/` (`per_session.csv`, `agreement_S.csv`, `agreement_C.csv`, `agreement_pairs.csv`, `summary_by_subset.csv`, `pair_stability.csv`, `consensus_split_half_correlations.csv` in the same format as the Step 1 matrix, `consensus_z_pairs.csv`, `per_letter_accuracy.csv`) and `figures/cross_session/` (`session_agreement.png`, `per_letter_accuracy.png`). The data folder is git-ignored. Each Step 3 run overwrites the two Step 3 figures in its `--figdir`, so the committed figures come from the default run.

## Next steps

- Look at why the x-y pair changes over the ten sessions (Step 5), if a cause can be found in the session metadata.
- Check the p/q mirror-image idea against the pen trajectories (the classifier cannot help here, see Step 4).
- Finish the go/no-go for the PyTorch reimplementation (see "Status and direction" at the top): run Gate B (mini-batch training, validation CER, checkpoint selection and the swapped-text control), on a Colab GPU. Then build it in stages: single-session GRU with greedy decoding and CER, optional language model.
- Compute the closed-loop decoder's CER from `rnn_decodedText` in `sentences.mat` against `intendedText`, as a baseline on the same sentences.