# Studies 01–06 · What survives a change in the system?

A learner can make fewer forecast errors for three different reasons. Its inputs might preserve more information, its updates might exploit that information better, or its particular implementation might finish more work before a deadline. The first six studies try to separate these explanations. **Transfer changed the answer.** A learner that won on a structured change lost on a blind valve simulation. A later model found every replacement pair of delayed inputs but still made worse forecasts early in recovery.

## Recheck the numbers

Run from the repository root with Python 3.10 or later. Both commands work offline with the standard library.

```sh
python3 experiments/controlled/run.py
python3 experiments/controlled/run.py --bootstrap
```

The [audit](../experiments/controlled/run.py) checks six CSV files, verifies seed coverage and reconstructs selected means, medians, win counts and relative improvements. The second command adds two paired uncertainty estimates. A failed check exits with a nonzero status. The [Study 04 replay](../experiments/shift/README.md) runs the learner itself on generated observations.

| Study | Evidence available here | What remains outside this check |
|---|---|---|
| 01 | Reported results from the exploratory pendulum note | Model fits and timings |
| 02 | Numerical substitution in the variance bound | Proof, simulator and episode data |
| 03 | Squared errors and state energy on a dense task, paired adaptation scores on four other tasks | Learner training and the original timing harness |
| 04 | Separate executable synthetic replay | Full development search and auxiliary tests |
| 05 | Paired rollout scores for blind evaluation and later confirmation | Latent pair traces and raw trajectories |
| 06 | Per-episode scores, discovery counts and recorded CPU timings for selected methods | New timing measurements, weather data and full model search |

### Reading the scores

In Studies 02–06, a hidden change occurs during an episode. At each forecast origin, the learner knows the current state and the planned control inputs. It holds its parameters fixed and feeds its own predictions back through the rollout. It only learns from real transitions when the observed stream resumes. Future market signals would require a separate evaluation because they are unavailable in advance.

For one episode, sum squared forecast errors over outputs, leads and the selected origins. Divide by the sum of squared true states over those same entries and take the square root. Average these **episode scores** with equal weight. Lower is better. Early scores pool the forecasts issued 16, 32, 64, 128, 256 and 512 observations after the change. Later columns score one origin each. Rollouts span 100 steps in Studies 02–04 and 256 in the coupled tests below.

Error reduction in percent is `100 × (1 − mean(candidate) / mean(reference))`. We use full-precision values before rounding. A win is a strictly lower score on the same episode. CPU savings use a ratio of medians. These quantities answer different questions.

## 01 · A simple baseline changes the speed story

An exploratory experiment predicted a pendulum’s next change in angular velocity from angle, velocity and torque. A compact gate multiplied one learned projection by a polynomial of another. Each fit used 1,024 simulated transitions. Passing required normalized root mean squared error at most 0.01 on validation and unseen examples.

| Predictor | Parameters | Median CPU time | Passes in 20 trials |
|---|---:|---:|---:|
| Compact polynomial gate | 14 | 1.10 ms | 19 |
| 32 SiLU units trained with Adam | 164 | 175.57 ms | 12 |
| Full fifth-degree regression | 56 | 1.17 ms | 20 |
| Additive fifth-degree regression | 16 | 0.32 ms | 20 |

The clock included initialization, fitting and validation. The gate already performed several small regression fits during initialization. Counting only its subsequent optimizer steps would omit much of the work.

Randomly mixing the three channels exposed the limit of the additive model. Its passing count fell to zero. The compact gate still passed 19 times and full polynomial regression passed 20 times. The evidence supports a compact representation for this simulator. The speed advantage depends on which implementation serves as the reference.

## 02 · How much information can a narrow input preserve?

In a constructed process with independent controls uniform on a sphere, the hidden interaction is a quadratic form with equally many positive and negative unit eigenvalues. The predictor may choose up to `p` linear measurements per fresh control **before** seeing it. The model may remember older measurements and process them nonlinearly.

For this setting, the study bounds the missed fraction of forecast variance explained by full controls from below by `1 − p / (d − p)` for even dimension `d` and `0 ≤ p ≤ d/2`. Substituting 64 channels and three projections gives **95.1%** at the reported 100-step horizon. A system that inspects the full current input to choose its projections falls outside the assumptions.

A separate empirical test exposed the 12-channel products directly to an online learner. Each simulator used 64 fresh paired streams under a common 10 ms median CPU ceiling per episode.

| Hidden change | Product learner | Tuned SwiGLU with Adam | Relative error reduction, reported 95% interval |
|---|---:|---:|---:|
| Sensor rotation | 0.815 | 0.984 | 17.1% [16.1%, 18.2%] |
| Nonlinear physics | 0.939 | 0.924 | −1.6% [−4.7%, 1.3%] |

The product learner already performed better before the rotation. The interval for the difference between the two increases in error included zero. Lower error during recovery alone cannot establish faster recovery.

## 03 · Alternating the two sides of an interaction

The predictor learns two products of input projections per output. On each step it holds one factor fixed and updates the other, making the fitted contrast linear in the weights that change. The follow-up used one setting on four 12-channel environments after the first evaluation. Each row represents 128 paired episodes. The dead-zone task reused the physics settings.

| Follow-up | Split update | Tuned SwiGLU | Conditioned SwiGLU | Wins vs tuned | Reduction vs tuned |
|---|---:|---:|---:|---:|---:|
| Nonlinear physics | 0.7718 | 0.9209 | 0.8539 | 124/128 | 16.19% |
| Changed drive and mixing | 0.6728 | 0.7308 | 0.7442 | 113/128 | 7.94% |
| Dead zone and feedback | 0.6037 | 0.7752 | 0.6530 | 128/128 | 22.12% |
| Sensor rotation | 0.9162 | 0.9745 | 0.9180 | 109/128 | 5.98% |

The conditioned baseline has access to the same learned spatial preprocessing. In the rotation experiment that control nearly erased the advantage. On nonlinear physics the reduction remained 9.61% against the conditioned version.

**A counterexample from the earlier primary test.** On the 64-channel dense task, the original two-product model scored 1.0364 against 0.9726 for decay alone. A predictor given the true law scored 0.2695. The dense test used a different learner variant and different seeds from the split follow-up. The audit reconstructs this comparison from each episode’s squared errors and state energy.

## 04 · A blind test reverses the ranking

One hidden direction out of five changed in the primary system, along with state decay, input scale and the nonlinear law. Each candidate used eight development streams. The frozen settings then faced 128 held-out episodes per environment. Models estimated the dynamics without a switch label or the simulator’s gains.

| 64-channel environment | Local cell early | Conditioned SwiGLU early | Local cell at 2,048 | Conditioned SwiGLU at 2,048 |
|---|---:|---:|---:|---:|
| Structured shift | 0.931 | 1.008 | 0.263 | 0.313 |
| Independently designed valve | 0.649 | 0.642 | 0.305 | 0.274 |

On the structured shift, the local cell reduced late error by **15.9%** (reported paired 95% interval 9.4% to 21.7%). It lost both windows on the valve. Study 05 later used that valve for development, so subsequent improvements on it have a different evidentiary status.

## 05 · Fixing the update schedule after a failed transfer

The next task coupled two states across 64 inputs. Two delayed channel pairs changed at a hidden switch. Six shared projections fed both state predictions. When the local learner lost to Adam, we gave both learners the same sequence of proposed pairs to isolate the contribution of the search.

| Comparison | Episodes | Early | At 2,048 | At 4,096 |
|---|---:|---:|---:|---:|
| Blind, local | 64 | 0.9091 | 0.5346 | 0.5028 |
| Blind, Adam | 64 | 0.8215 | 0.2338 | 0.2003 |
| Blind, shared pair proposals, local | 64 | 0.9009 | 0.5333 | 0.5014 |
| Blind, shared pair proposals, Adam | 64 | 0.8223 | 0.2340 | 0.1999 |
| Follow-up, original local schedule | 128 | 0.9048 | 0.5298 | 0.4994 |
| Follow-up, revised local schedule | 128 | 0.8472 | 0.2583 | 0.2397 |
| Follow-up, Adam | 128 | 0.8195 | 0.2419 | 0.2075 |

Shared pair proposals left the gap nearly unchanged. A diagnostic search on 64 additional streams then selected a smaller initial projection step and a reduction to 40% of the update rate once 340 steps had passed since an alarm. On 128 fresh streams from the now-known system, the revised rule cut error at 2,048 by **51.2% relative to the original local schedule**. Adam still had the lowest error. The follow-up tests the repair within a known system.

## 06 · A useful speed gain with an early accuracy cost

The next blind test used 96 episodes, each with a hidden change after 7,000 to 7,600 transitions. Search ran when residuals or other evidence suggested the learned delay pairs might be stale. All three models below used the same search algorithm. Each model chose its own pairs.

| Model | Early | At 2,048 | At 4,096 | Train ns/step | Predict ns/step | Pairs found at 512 |
|---|---:|---:|---:|---:|---:|---:|
| Local, four projections | 0.8330 | 0.2075 | 0.1686 | 427.5 | 35.7 | 153/192 |
| Local, six projections | 0.7996 | 0.1815 | 0.1392 | 475.7 | 44.6 | 177/192 |
| Study 05 Adam, retuned | 0.7965 | 0.2660 | 0.2357 | 535.0 | 50.1 | 171/192 |

All three recovered both replacement pairs without extras in every episode at 2,048. The four-projection model spent **28.7% less CPU time per prediction** than the reference. Early error was 4.58% higher. The planned test required lower error across all three windows and lower confidence bounds above 20% for training savings and 10% for prediction savings. The model failed the joint test.

**Separating the optimizer from the architecture.** Across 128 further episodes, each of three training configurations used identical proposed pairs and initializations. Changing only the projection gradient scaling from one statistic per weight to one per projection saved 13.76%, 13.98% and 14.11% of median training time. Error reductions at 2,048 were −0.37%, +0.18% and −0.08%. All three reported confidence intervals for that error comparison included zero. This leaves an accuracy difference unresolved.

**External check.** For 730 one-day forecasts per city in 2014–2015, the earlier Adam model had lower pooled temperature RMSE than the four-projection learner in Seattle (2.388 vs 2.684 °C) and New York (3.243 vs 3.407 °C). These two series share calendar dates. The check used one initialization per city and disabled delay search.

## Evidence map and limitations

All six extracts contain selected numeric columns from simulated episodes. Each row pairs measurements from the same seed. The seed range is inclusive. Source values retain their recorded decimal precision.

| Extract | Seeds | Origin and fields |
|---|---:|---|
| [03 dense](../evidence/controlled/03_dense.csv) | 5100–5227 | Primary scores for environment 0. Shared target energy and sum of squared errors for three models |
| [03 follow-up](../evidence/controlled/03_followup.csv) | 6100–6227 | Adaptation scores from the four stress tests. `swi` is the tuned baseline and `compact` the conditioned baseline |
| [05 blind](../evidence/controlled/05_blind.csv) | 55100–55163 | Joint transfer scores. `fixed` identifies shared proposals that evolve over time |
| [05 confirmation](../evidence/controlled/05_confirm.csv) | 60000–60127 | Schedule comparison with each learner choosing its own pairs |
| [06 transfer](../evidence/controlled/06_transfer.csv) | 74100–74195 | First timed pass. `hit` counts correct pairs and `extra` counts false discoveries |
| [06 matched](../evidence/controlled/06_matched.csv) | 75100–75227 | Controlled scaling comparison. `row` and `coordinate` refer to the two update granularities |

In Studies 05 and 06, `late` refers to 2,048 observations and `persist` to 4,096. Times come from single-thread CPU measurements on an arm64 Mac. Training includes discovery and updates. Frozen prediction excludes simulation, scoring and file I/O. Separately timed runs on other hardware can differ.

The optional bootstrap resamples whole paired episodes with replacement 20,000 times for the Study 03 physics comparison and Study 05 schedule change. It uses Python’s random generator with seed 2603 and reports the 2.5th and 97.5th percentiles. The original analysis used a different random generator, so small differences are expected. Intervals are pointwise and conditional on the selected models.

The built-in checksums detect changes to the extracts relative to this release. They cannot establish original data provenance or independent preregistration. The measurements do not establish trading returns.
