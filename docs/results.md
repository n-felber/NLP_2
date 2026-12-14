# Experimental results

All accuracies use the complete corresponding split; invalid LLM predictions count as incorrect. Validation was used for all model and prompt selection. The 1,532 test examples were evaluated after freezing the choices. Results below are from the submitted runs, not expectations or repeated test evaluations.

## Transformer experiments

| Model | Full-data baseline | Best subset trial (30%) | Optimized full-data | Selected full-data run |
|---|---:|---:|---:|---|
| Random RoBERTa | 50.8% | 54.5% (11) | 51.3% | `f2ev6s8c` (optimized) |
| Pretrained RoBERTa | 87.7% | 84.5% (6) | 87.2% | `aw20bflz` (baseline) |

15 random and 10 pretrained subset trials completed; one pretrained attempt failed and was repeated successfully. Best validation accuracy by trial (percent):

| Study | Trial IDs | Accuracy in trial order |
|---|---|---|
| Random subset | 0–14 | 51.9, 50.8, 50.8, 50.8, 51.6, 53.9, 53.5, 53.3, 50.8, 51.5, 50.8, 54.5, 50.8, 50.8, 53.6 |
| Pretrained subset | 0–10 | 50.8, 50.8, 50.8, 81.9, 84.2, failed, 84.5, 50.8, 50.8, 83.8, 50.8 |

| Setting | Random baseline | Pretrained baseline | Random optimized | Pretrained optimized |
|---|---:|---:|---:|---:|
| Learning rate | 1e-4 | 2e-5 | 1e-6 | 1e-5 |
| Weight decay | .01 | .01 | 0 | .1 |
| Hidden dropout | .1 | .1 | .011618 | .093196 |
| Classifier dropout | .1 | .1 | .494605 | .069367 |
| Warmup fraction | .1 | .1 | 0 | .1 |
| W&B run | `209oqocx` | `aw20bflz` | `f2ev6s8c` | `z2grj7un` |

Shared: seed 42, batch size 256, BF16 autocast with FP32 parameters, AdamW, linear warmup/decay, gradient norm clipping 1, maximum 30 epochs, patience 7 on validation accuracy. The baseline best epochs were 1 (random) and 8 (pretrained). The TPE search used learning rates {1e-6, 1e-5, 1e-4, 1e-3}, weight decay {0, .001, .01, .1}, hidden dropout [0, .3], classifier dropout [0, .5] and warmup fractions {0, .05, .1, .2}; multivariate TPE, three startup trials, no pruning except non-finite training loss. Optimized full-data training took 14m 19s and 29m 28s respectively. Dropout values are rounded here; exact values are in the Optuna study and W&B configuration.

## LLM prompt experiments

Same Qwen4-35B-A3B Compact v3 quantization, temperature 0, native thinking off, 1,000 validation examples and the final answer parser for all four completed runs.

| Prompt | Accuracy | Invalid | Inference duration | Input tokens | Output tokens | W&B run |
|---|---:|---:|---:|---:|---:|---|
| Zero-shot | 83.3% | 14 | 30m 22s | 95,729 | 30,618 | `iv92uhho` |
| Detailed zero-shot | 85.3% | 3 | 22m 44s | 145,729 | 16,872 | `l3nbhzp8` |
| Few-shot | 90.3% | 44 | 43m 33s | 440,729 | 40,047 | `cxogvoge` |
| Explicit reasoning | 94.9% | 0 | 3h 28m 17s | 143,729 | 294,301 | `0a8qe7jy` |

The reasoning prompt won on validation (+11.6 percentage points over zero-shot) and required substantially more generation. Its comparison of consistency, temporal order and commonsense plausibility was visible in the generated answer; this is distinct from native thinking mode. Early aborted zero-shot runs revealed answer-formatting problems; the prompt and parser were fixed before the four completed runs. The final parser accepts explicit first/last-line answers, rejects conflicting explicit answers and never retries invalid outputs. Few-shot reasoning and XHigh were omitted to finish the three held-out evaluations before the deadline.

## Final held-out evaluation

| Model | Validation | Test | Correct / 1,532 | Invalid | Inference duration | Test W&B run |
|---|---:|---:|---:|---:|---:|---|
| Random RoBERTa | 51.30% | 51.50% | 789 | 0 | 2.93 s | [`xh1mfy9x`](https://forge.coreweave.com/wandb/user-uni/nlp-2/runs/xh1mfy9x) |
| Pretrained RoBERTa | 87.70% | 64.16% | 983 | 0 | 2.96 s | [`3w7lcjem`](https://forge.coreweave.com/wandb/user-uni/nlp-2/runs/3w7lcjem) |
| Qwen4 | 94.90% | 83.09% | 1,273 | 0 | 5h 26m 6s | [`6ypk3f1w`](https://forge.coreweave.com/wandb/user-uni/nlp-2/runs/6ypk3f1w) |

Transformer test losses: 0.69255 (random), 1.43203 (pretrained). Qwen4 test token counts: 220,055 prompt and 461,112 completion. Inference durations are measured by the evaluation scripts; Transformer batching and sequential LLM generation differ, so these are pipeline runtimes, not isolated hardware throughput measurements.

### Confusion matrices

Rows are actual labels, columns are predicted labels. All invalid counts are zero.

| Model | Actual | Predicted H1 | Predicted H2 | Invalid |
|---|---|---:|---:|---:|
| Random | H1 | 733 | 48 | 0 |
| Random | H2 | 695 | 56 | 0 |
| Pretrained | H1 | 472 | 309 | 0 |
| Pretrained | H2 | 240 | 511 | 0 |
| Qwen4 | H1 | 650 | 131 | 0 |
| Qwen4 | H2 | 128 | 623 | 0 |

Random RoBERTa predicts H1 on 93.2% of examples; the majority-class baseline is 50.98% (781/1,532). Pretrained RoBERTa and Qwen4 agree with the reference label on 857 examples; only Qwen4 is correct on 416, only RoBERTa on 126, and both are wrong on 133.

## Qualitative error analysis

I checked index and label alignment across all three prediction files, then used `random.Random(42)` to sample three examples from each of four mutually exclusive outcome groups (in the order below). Indices are zero-based in the course test split. No predictions or labels were modified.

| Group (size) | Index | Observation from sample |
|---|---:|---|
| Random wrong, both others correct (424) | 1187 | Need for puppy chew items explains why carrots worked; random model chooses unrelated beets. LLM's reference to SWAG is unsupported despite its correct answer. |
| | 226 | Wanting a yard motivates leaving an apartment more directly than buying a hot tub. |
| | 45 | Muscle strain bridges weightlifting and a cold bath for pain; the alternative describes relief after the second observation. |
| Pretrained wrong, LLM correct (416) | 1403 | Enjoying mining explains happiness; finding coal is routine for a miner, though “poor” is ambiguous. |
| | 435 | Putting a star on top of a Christmas tree increases combined height; putting it beside the tree does not. |
| | 390 | Not being ready for a child explains distress at a positive pregnancy test; sleepiness does not explain tears. |
| Pretrained correct, LLM wrong (126) | 364 | Family dinner (reference) and believing the parents' relationship was good (LLM) both fit the divorce announcement. |
| | 218 | Being invited to a spelling bee is the reference; the LLM favors practicing, another plausible event. |
| | 1124 | LLM chooses the boyfriend's desire to marry and assumes they walked together; the reference introduces the friend who accompanied her. |
| Both pretrained models wrong (133) | 269 | LLM assumes the neighbors parked at the beach, although the second observation does not specify the location; the reference changes the destination to a museum. |
| | 246 | Unclear pronouns and the reason for being expelled from the library permit competing interpretations. |
| | 1192 | Reference says pancakes had no fruit; both models favor consuming the blueberries, a plausible explanation for saying goodbye to them. |

The three sampled random-only errors all have label H2, consistent with the observed H1 bias. The LLM explanations show useful physical, emotional and temporal reasoning in some cases, but also unsupported assumptions and confident interpretations of ambiguous narratives. Examples 218 and 1192 illustrate potential annotation ambiguity, not independently established labeling mistakes. RoBERTa's internal decision process is not observable from its class predictions alone. The 12 outcome-stratified examples are illustrative, not a representative estimate of error-type frequencies.

## Interpretation and comparison to expectations

| Model | Expected validation / test | Observed validation / test | Test minus expected (pp) |
|---|---:|---:|---:|
| Random Transformer | 75% / 60% | 51.30% / 51.50% | -8.50 |
| Pretrained Transformer | 90% / 80% | 87.70% / 64.16% | -15.84 |
| LLM | 98% / 95% | 94.90% / 83.09% | -11.91 |

The anticipated ranking was correct, but all scores were lower than expected. Random initialization did not yield useful classification performance under the tested budget; its optimized run improved validation only 0.5 pp over baseline. Low training accuracy and losses near log(2) in the subset trials suggest poor learning rather than good generalization. Pretrained fine-tuning was much more effective, although the optimized full-data configuration did not improve over its baseline (-0.5 pp). Identical random subset hyperparameters in trials 6 and 11 produced different best accuracies (53.5% and 54.5%) despite the fixed seed; single-run comparisons have limited precision.

| Architecture | Validation | Test | Validation minus test (pp) |
|---|---:|---:|---:|
| P1 word2vec classifier | 66.20% | 51.04% | 15.16 |
| P1 word2vec + GRU | 70.90% | 53.85% | 17.05 |
| P2 random RoBERTa | 51.30% | 51.50% | -0.20 |
| P2 pretrained RoBERTa | 87.70% | 64.16% | 23.54 |
| P2 Qwen4 | 94.90% | 83.09% | 11.81 |

Compared with P1 GRU, pretrained RoBERTa improves test accuracy by 10.31 pp and Qwen4 by 29.24 pp. Qwen4 exceeds pretrained RoBERTa by 18.93 pp at much higher inference cost. The pretrained models have substantial validation-to-test gaps; rising validation loss while training loss falls suggests overfitting during Transformer training. A split distribution difference, validation selection effects and annotation ambiguity are plausible contributors, but this analysis does not establish their relative contributions. The LLM's pretraining exposure to ART cannot be ruled out. There was no model adjustment using test outcomes. The final takeaway is that pretraining and prompt design were beneficial in these experiments, while randomly initialized training and the limited additional HPO did not produce a strong model.
