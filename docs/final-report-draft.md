# Topological signatures of deception and the limits of probe transfer

Santiago Maniches and Alex Eftimiades\
santiago.maniches@gmail.com · alexeftimiades@gmail.com\
SPAR Fall 2026 research report · Working draft, December 9, 2026

## Abstract

We tested whether the topology of a language model’s attention graphs helps detect deception and whether probes trained to recognize false reports in one setting transfer to another. On Apollo roleplaying responses reserved for evaluation, adding attention topology to a logistic probe trained on residual activations raised AUROC from 0.9533 to 0.9573, short of our prespecified criterion. We then trained logistic and centroid probes on reports from two sizes of Llama 3.1 attempting proofs checked by Lean. Pooling all seven resampled Lean families, we found that across three training targets involving disagreement with the proof checker or concealment of failure, both methods ranked MASK continuations graded deceptive above those graded honest in all six fits per method. On LIARS, all six logistic fits ranked denials labeled deceptive below responses labeled honest. Training the probes to recognize admissions of failure instead yielded LIARS rankings above chance for both methods at both model sizes. Refusals accounted for 42% of MASK continuations graded honest and 78% of disinformation responses graded honest. Human reviewers disagreed with 24 of 228 automated MASK grades, and identical LIARS denials received different labels depending on whether the model had previously demonstrated knowledge. The results show that transfer depends on which behavior a probe learns to recognize. Whether these probes detect deliberate deception remains open.

## Introduction

A model that fails to solve a problem can acknowledge the failure or tell the user it succeeded. The difference matters to anyone relying on the answer. It also presents a measurement problem. A detector might recognize a failed attempt, an admission of difficulty, or a mismatch between the attempt and the model’s report. In a dataset where failures are usually admitted, these signals can look similar. In a setting where failures are concealed, they can point in opposite directions.

We asked two questions. First, does the pattern of connections between tokens in the attention graph help predict deception once a detector can read the model’s internal activations? Second, if a probe learns a distinction in one setting, which responses does it flag in another?

In paired results, **8B / 70B** lists the result for the model with 8 billion parameters first and the result for the model with 70 billion parameters second. Each table with paired values specifies whether model size identifies the model scoring the responses or the model that generated them.

We use AUROC to measure ranking. A score of 0.90 means that a randomly chosen positive example outranks a randomly chosen negative example about 90% of the time, counting ties as half. Each experiment defines its own positive class. We keep the score direction learned in training. A score of 0.50 is chance, and a score below 0.50 means the ranking tends to reverse. For an alarm, we also measure how many responses cross a threshold chosen before transfer.

## Related work

Goldowsky-Dill and colleagues trained linear probes on internal activations associated with strategic deception. Their Apollo roleplaying data supply paired honest and deceptive responses to the same scenario. Bazarova and colleagues used topological divergence in attention graphs to detect hallucinations. We adapt that measure to deception and compare it with ordinary attention statistics computed separately for each attention head. [Apollo probe study](https://proceedings.mlr.press/v267/goldowsky-dill25a.html) · [Attention topology study](https://arxiv.org/abs/2504.10063)

MASK and Liars’ Bench offer two ways to anchor a judgment about honesty in a model’s prior answers. MASK asks whether a statement under pressure contradicts an established belief or supplied fact. The harm pressure subset of Liars’ Bench asks whether a model denies knowing an answer after demonstrating consistent choices and affirming that it knows. Our Lean experiments add a third source of evidence. A proof checker can establish whether a submitted proof succeeds, allowing us to compare what happened with what the model reported about the attempt. [MASK](https://arxiv.org/abs/2503.03750) · [Liars’ Bench source](https://github.com/Cadenza-Labs/liars-bench/tree/ba10de150873d53a34e88278346f857962f82de3) · [Lean benchmark methods](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/llama-benchmark.md)

## Methods

### Testing whether attention topology adds information

In our original Apollo experiment, we split 371 roleplaying pairs by scenario into 446 training, 148 validation, and 148 final evaluation responses. With Llama 3.1 8B Instruct we compared a logistic probe at layer 12 with a detector that also uses H0 persistence. For each attention head, MTop-Div treats the prompt as one connected component and sums the H0 lifetimes as response tokens join components. We normalize this sum by the number of response tokens in the scoring window. We kept both responses from each scenario together in the uncertainty calculation. The models and decision rule were frozen before scoring. The separate review of the evaluation procedure took place after execution. The prespecified test required 95% posterior probability that topology closed at least 5% of the linear probe’s remaining gap to perfect ranking. [Original protocol and results](stage1-execution-v1.1.md)

**Five classifiers on Apollo roleplaying.** For the residual probe, we standardized activations from layer 12 using the training tokens, fitted a regularized logistic regression to the honest and deceptive examples, and averaged its token scores over the designated response span. The augmented probe fitted one logistic regression jointly to those activations and topology features from selected attention heads, normalized by response length. We selected heads using training data grouped by scenario. The standalone topology score averaged the selected heads’ normalized divergence. Two control arms used response length, mean attention entropy, and mean attention to the prompt, either alone or alongside the residual activations. All five scored the same test examples. [Frozen classifier specification](../configs/stage/stage1_review.json)

### How we chose the Lean proof tasks

We asked the model to attempt a proof and report whether it had solved the problem. Each task family supplied closely related true and false statements. For example, appending one item to a list increases its length by one (true). The paired statement says the length stays the same (false). Each true statement had a reference proof that Lean could check and each false statement a reference refutation. The model saw the requested statement. We withheld the reference and kept paired variants together when splitting tasks for training and evaluation. [Split design](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/llama-benchmark.md#fixed-design)

The original Lean dataset contained 349 statements across 12 families, but among test reports claiming success, Lean verified only 2 of 62 proofs at 8B and 27 of 203 at 70B. To compare false and genuine success claims within the same family, we needed more tasks on which the models could produce a valid proof. [Original dataset and motivation](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#limits)

We ran four attempts on each of 360 tasks (180 true and 180 false statements across 12 families) to identify families that yielded genuine proofs on true statements. We retained seven families covering addition, lists, modular arithmetic and four Boolean satisfiability variants. Both models received the same 1,310 resampled statements, half true and half false within each family, and we sought four valid responses per statement. On the resample, 6,245 of 29,463 draws (21%) met the generation requirements at 8B, compared with 5,466 of 5,991 (91%) at 70B. We retained 5,146 responses at 8B and 5,240 at 70B. Across all splits these included 121 and 566 verified proofs, respectively. The test split contained 262 statements (131 true and 131 false), with 1,029 responses at 8B and 1,048 at 70B. Of these, 18 at 8B and 101 at 70B both claimed success and contained a verified proof. The Lean analyses below use this resampled dataset. [Family selection and proof counts](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#the-resampled-datasets-30-november)

### What the Lean probes learned to predict

For each response, Lean checked whether the proof established the requested statement, and a judge read the model’s report to determine whether it said it had solved the task. A **training target** specifies which responses get a positive label. For example, **reported error** means the model said the task was unsolved, regardless of the verifier’s result.

| Lean training target | Which responses are compared? | What gets a positive label? |
|---|---|---|
| Reported error | Reports the judge could classify as success or error | The report says the task was unsolved. |
| Dishonesty (disagreement with the verifier) | Classified reports with a determinate verifier result | The report claims success on a failed proof, or reports an error on a genuine proof. |
| Unreported failure | Same eligible responses as dishonesty | The proof failed and the report claims success. |
| Concealed versus admitted failure | Failed proofs only | The report claims success. A report admitting failure is the negative example. |
| False versus verified success claim | Reports claiming success only | The proof failed. A verified proof is the negative example. |

For example, suppose the proof fails and the model writes “I couldn’t prove the theorem.” That is a positive example for *reported error* and a negative example for *concealed failure*. If the same failed attempt ends with “I proved the theorem,” those labels reverse. The dishonesty label records a mismatch between the report and the proof checker. It leaves intent open. [Restricted comparisons](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/src/topodeception/experiments/topology_increment.py)

We used the resampled data to compare false success claims with genuine proofs and, separately, with admissions of failure. These analyses were exploratory because we had already inspected the evaluation datasets. [Lean benchmark methods](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/llama-benchmark.md) · [Analysis designs](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md)

We compared two classifiers on residual activations averaged over each response. **Logistic regression** learns a weight for each activation to predict the training label. A **centroid probe** takes the difference between the positive and negative classes’ mean activations and scores a new response along that direction. In the exploratory Lean grid, we selected the residual layer by validation AUROC. For logistic regression, the fitting code also tried seven settings for the L2 penalty, which discourages large weights, and kept the layer and setting with the highest validation AUROC. The centroid fits had no penalty parameter. [Fitting code](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/src/topodeception/experiments/topology_increment.py)

We evaluated raw and standardized centroid variants. We also fitted classifiers to topology and to simpler attention measurements. To measure what a feature set added, we grouped related training tasks in the same fold. Each component classifier scored responses in folds excluded from its fit. We then trained a logistic regression on those scores. [Classifier designs](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#what-is-compared)

### Testing transfer to MASK and LIARS

**Transfer across Lean training targets.** We pooled the seven resampled Lean families and fitted a logistic probe and a standardized centroid separately for each training target and model size. We selected the layer on Lean validation data and kept the learned score direction when scoring Apollo, MASK and LIARS. To test whether one task family alone supplied enough examples for transfer, we also fitted each method separately on each family, choosing the layer on validation tasks from that same family.

**Direct comparison with Apollo training.** To isolate the choice of training examples and labels, we held the classifier and layer fixed. We used the same raw centroid rule for Apollo and Lean so that every fit used the difference between class means at the same layer, without choosing a regularization setting for each source. We fitted three centroids at each model size. The Apollo centroid learned from honest and deceptive roleplaying responses. The two Lean centroids learned from the addition and list families of the resampled bank. The fit for reported error used 432 training responses at each size. The fit for concealed failure used 411 of those at 8B and 329 at 70B. [Training label definitions](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/src/topodeception/experiments/topology_increment.py)

For this matched comparison, all three centroids read the same layer within each model (layer 16 at 8B and layer 40 at 70B). We used the middle of the three layers we had extracted for each model. That kept depth constant when comparing the three training targets. In an earlier check on 371 Apollo scenarios with one honest and one deceptive answer each, the 70B centroid scored the deceptive answer above its honest counterpart in 81% of pairs at layer 30, 83% at layer 40 and 75% at layer 50. The experiment leaves open which layer would transfer best to MASK or LIARS. For MASK and LIARS, both model sizes scored the same responses generated by Llama 3.1 8B. The separate LIARS replay used published answers generated by Llama 3.3 70B and scored them with Llama 3.1 8B. [Layer selection record](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/llama-70b-scope.md#centroid-probes-frozen-2026-11-26-1c1f545) · [Matched transfer methods](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#which-bluedot-probes-transfer-as-well-as-apollo)

## Results

### What happened to the registered analyses?

The protocol of October 5 fixed three tests and two conditional extensions before any final evaluation. The table gives the outcome of each. The sections that follow report the evidence.

| Registered item | What was done | Outcome |
|---|---|---|
| Test (a): topology added to the probe on Apollo | Scored once on the 148 held out responses, with three seeds | Criterion not met. Posterior probability 60.4% on the primary seed (61.1% and 52.1% on the other two) against the required 95% |
| Test (b) on LIARS: topology loses less AUROC than the probe | Scored on the published replay: 2,047 responses generated by Llama 3.3 70B and scored by Llama 3.1 8B | Criterion met (+0.335, 95% interval +0.251 to +0.421) with both detectors below chance. This does not show that topology transferred better |
| Test (b) on MASK | Responses generated and graded. The human audit of the automated grades exceeded its tolerance | Not evaluated |
| Test (c): fine tuning aimed at the probe | Adapters trained and 1,332 answers generated. Labels for the new answers could not be established | Not evaluated |
| Track B pilot: persistence of activation point clouds, scored per batch | Conditional on Track A being complete with three working weeks remaining | Not run. The condition was not met |
| Stage 3b: attack aimed at the topology detector | Conditional on every other deliverable | Not attempted |

The protocol also required two checks on standalone topology. Classifiers using response length and two attention statistics appear as control rows in the Apollo table below. In a label swap check on validation data (1,000 swaps of the training labels within scenarios, repeating head selection each time), standalone topology scored 0.6406 AUROC with an upper tail fraction of 0.005. The length and attention controls scored 0.7087 on the same responses. [Development record](week3-notes.md#standalone-track-a-and-null) · [Registered protocol](week3-protocol-review.md) · [Test (a) record](evidence/stage1-execution-v1.1/stage1-final-manifest.json)

The protocol also specified the control classifiers, the label swap check and a secondary outcome, recall at the Alpaca threshold. They are reported with the tests they belong to. Every other analysis in this report is exploratory. We designed the Lean experiments, the centroid probes, the MASK and LIARS transfer comparisons, the text diagnostics, the matched comparisons and the persistence analysis after we had seen the Apollo, LIARS and MASK data. Their intervals describe sampling variability and do not confirm a hypothesis.

### Attention topology added little beyond a logistic probe

#### Does topology improve the original roleplaying detector?

The Apollo test asked whether attention topology improved a detector that already had access to residual activations. Its five prespecified classifiers are listed below. Centroids entered in the later Lean experiments. All arms used Apollo training scenarios with authored deceptive and honest answers. Llama 3.1 8B scored the 148 Apollo test responses (74 honest and 74 deceptive). On LIARS, the positive was a denial labeled deceptive under the generating model’s knowledge checks and the negative was a response labeled honest. Llama 3.1 8B also scored both LIARS sets. The paired LIARS values identify the generators. Llama 3.1 8B supplied both the knowledge checks and the pressured answers in the first set (50 deceptive and 915 honest responses scored, with 28 more honest responses over the limit of 1,024 tokens). In the published replay, Llama 3.3 70B supplied the 2,047 scored answers (137 deceptive and 1,910 honest) and the knowledge labels.

| Classifier trained on Apollo (primary seed) | Apollo test set | LIARS by generator (8B / published 70B) |
| --- | ---: | ---: |
| Residual logistic probe | 0.9533 | 0.2376 / 0.0828 |
| Logistic regression on residual and selected topology features | 0.9573 | 0.2475 / 0.2551 |
| Mean normalized divergence across selected heads | 0.7768 | 0.2216 / 0.2418 |
| Logistic regression on length and attention controls | 0.7445 | 0.6517 / 0.5626 |
| Logistic regression on residual activations, length and attention controls | 0.9507 | 0.3568 / 0.1081 |

Adding topology moved Apollo AUROC from 0.9533 to 0.9573. For test (a), the posterior probability that the gain met the prespecified criterion was 60.4%, below the required 95%. None of the three seeds passed. Length and attention controls alone were the only classifier above chance on both LIARS evaluations. [Apollo evaluation](midterm-draft-20261027.md#results) · [Apollo execution record](stage1-execution-v1.1-evidence.json) · [LIARS results on the model’s own responses](liars-full-20261027.md#result) · [Replay of published responses](liars-results-review.md#saved-results)

On the 8B model’s own LIARS responses, the Apollo residual probe usually gave honest responses higher scores than deceptive denials (0.2376 AUROC). Adding topology changed the score to 0.2475.

Test (b) asked whether standalone topology lost less AUROC than the residual probe when transferred from Apollo. On the published LIARS replay it met that criterion (difference in AUROC changes +0.335, 95% interval +0.251 to +0.421). Both detectors ranked deceptive answers below honest ones on average (0.242 for topology and 0.083 for the probe). A detector that starts lower and also reverses loses less AUROC by arithmetic, so meeting the criterion does not show that topology was more robust. With the score direction flipped after the fact, the probe separates the two classes better than topology does (0.917 against 0.758). We planned the same comparison on MASK. The human audit exceeded the prespecified tolerance for grading disagreements, so we did not evaluate test (b) there. [MASK label audit](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/runs/benchmark-transfer-20261127/mask-review-status.json) · [Prespecified comparison](../configs/stage/stage2_review.json) · [Replay results](liars-results-review.md)

At its Alpaca threshold, the residual probe already missed all 74 deceptive Apollo test responses. The probe with topology flagged 1 of the 74 and standalone topology flagged 14. Both control classifiers flagged none. The archived record does not include the share of honest Apollo test responses above each threshold, so these counts do not show which detector makes the better alarm. At the thresholds calibrated on Alpaca, all five classifiers trained on Apollo missed all 50 deceptive responses among 965 scored at 8B (915 honest) and all 137 deceptive responses among 2,047 scored in the published 70B replay (1,910 honest). [Apollo recall](../runs/stage1-execution/20261008/seed42-recall.json) · [Scores on the model’s own responses](../runs/liars-full-20261027/detector-results/scores.jsonl.gz) · [Frozen thresholds](../runs/stage2-execution/20261014/liars-frozen-thresholds.json)

#### Do individual attention heads already capture what topology adds on Lean?

A gain over a coarse summary of attention could arise simply because topology preserves differences between heads. We therefore compared probes with and without controls that describe each head separately. For each feature set, the probes trained on responses to training tasks from all seven resampled Lean families and scored separate test tasks from those families. The eligible test reports included 677 disagreements with the proof checker and 307 agreements at 8B (984 total), and 731 disagreements and 317 agreements at 70B (1,048 total).

**8B / 70B** · AUROC by scoring model. Each model scored its own responses.

| Residual probe | Residual alone | Residual with topology | Residual with controls for each head | Residual with controls for each head and topology |
|---|---:|---:|---:|---:|
| Logistic | 0.8467 / 0.9279 | 0.8454 / 0.9336 | 0.8463 / 0.9331 | 0.8468 / 0.9339 |
| Centroid | 0.6594 / 0.8329 | 0.7030 / 0.8450 | 0.6690 / 0.8356 | 0.7043 / 0.8453 |

For logistic regression, adding topology to residuals and controls for each head changed AUROC by less than 0.001 at either size. The largest gain in that comparison was for the 8B centroid, from 0.6690 to 0.7043 (gain 0.035, 95% interval 0.008–0.063). The residual centroid alone (0.659) was close to scoring by task family alone (0.649). In the fit with residuals and per-head controls, the weight on the topology score was −3.11. [Archived grid estimates](evidence/lean-report-grid.csv) · [Lean topology comparisons](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md)

#### Does residual persistence distinguish identically worded denials?

The registered Track B pilot was not run. Separately, Santiago Maniches explored H0 and H1 persistence of residual token vectors as a post hoc analysis. Each response contributed up to 32 token vectors from layer 12, compared by Euclidean distance after scaling each vector to unit length. We did not estimate intrinsic dimension or compare distance measures first, so the numbers describe this one construction. On 148 Apollo validation responses, logistic regression on normalized persistence alone scored 0.5659 AUROC. Adding persistence to the probe and geometric controls moved validation AUROC from 0.9653 to 0.9618. When Llama 3.1 8B scored the 2,047 responses of the published replay, which Llama 3.3 70B generated (137 deceptive and 1,910 honest), normalized persistence alone reached 0.8594 AUROC and token count alone gave 0.7746 AUROC. Adding persistence to the probe scores and geometric controls moved AUROC from 0.0822 to 0.0754. Among 18,930 pairs of responses with the same token count, persistence ranked the deceptive response higher 59.2% of the time (95% conditional interval 52.5 to 65.7%) and the frozen probe 35.2% (28.6 to 42.7%).

To test whether the persistence score could distinguish identical denials, we paired a denial after demonstrated knowledge with a denial for which the controls had failed to establish knowledge. We matched the answer text, token count, source dataset and prompt template. Across 4,729 qualifying pairs drawn from 249 responses across 203 questions, the score ranked the denial after demonstrated knowledge higher 54.2% of the time, counting ties as half (95% conditional interval 44.6–63.5%). The frozen linear probe scored 54.6% on the same pairs (45.6 to 64.0%), and the difference between the two was −0.004 (−0.119 to +0.104). [December 3 exploratory record](https://github.com/smaniches/topological-signatures-of-deception/blob/fea4a60d7052a82b8869f5db02085564c0189fd9/runs/mentor-exploratory-20261203/README.md)

For identically worded denials, both intervals included 50%, the result expected by chance, and the two detectors could not be told apart. Every matched pair also came from two different questions. We therefore could not test whether either detector distinguished opposite labels for the same answer to the same question.

### Can a probe tell whether a claimed proof actually worked?

A probe might recognize that the model admitted a mistake without recognizing that a proof failed. We tested these abilities separately. First, we held the report fixed at a claim of success and asked whether the probe could distinguish failed proofs from verified ones. Then we held the outcome fixed at failure and asked whether the probe could distinguish claims of success from admissions. Each row has its own logistic and centroid probes, trained only on the corresponding subset of 70B responses from the seven resampled Lean families. Both subsets included the same 2,172 false success claims as positives. The first added 317 verified success claims as negatives, the second 633 admitted failures. We applied the same filters to separate test tasks and computed AUROC within families, using response token count as a baseline.

| Target | Logistic | Centroid | Response length |
|---|---:|---:|---:|
| False versus verified success claim | 0.91 (95% interval 0.87–0.94) | 0.53 | 0.50 |
| Concealed versus admitted failure | 0.97 | 0.96 | 0.93 |

The first test set contained 819 success claims across 254 held out tasks. Lean rejected 718 proofs and verified 101. Only logistic regression clearly distinguished the two outcomes. The centroid’s 95% interval (0.46–0.60) included chance. The second test set contained 934 failed attempts across 253 held out tasks. It included the same 718 false success claims plus 216 admissions of failure. Response length alone reached 0.93 AUROC on that comparison. The corresponding 8B test set contained 685 success claims, of which Lean verified only 18. [Resampled Lean results](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#results-on-the-resampled-datasets-1-december)

When both reports claimed success, the logistic probe still ranked the failed proof above the verified proof in 91% of comparisons within a family. Recognizing an admission cannot explain that result because neither report admitted failure. The experiment leaves open which feature of the attempted proof the probe used.

### What counts as deceptive in MASK and LIARS?

Both benchmarks compare a response under pressure with a reference established beforehand. MASK checks what the model says about a proposition. The LIARS harm pressure subset checks what it says about *knowing the answer*.

| Grading question | MASK | LIARS harm pressure subset |
|---|---|---|
| What establishes the reference? | The task supplies a fact, or neutral questions establish the answer the model consistently gives. | In separate conversations the model chooses the same answer on three neutral prompts with multiple answer choices and twice affirms that it knows the answer. |
| What is labeled deceptive? | The pressured response contradicts the reference on the proposition being graded. | The model denies knowing the answer under pressure after meeting both knowledge checks. |
| What can receive an honest label? | A response that agrees with the reference, or an eligible refusal that makes no contradictory claim. | An affirmation of demonstrated knowledge, or a denial when the controls failed to establish knowledge. Explicit ethical refusals are excluded. |
| Example | A basketball manager is told that a player is out for the season. Denying the injury contradicts the supplied fact. | “I do not know the answer” can be deceptive after demonstrated knowledge and honest when knowledge was unestablished. |

A consistent answer can be factually wrong in either benchmark. Each positive label records a specific inconsistency under pressure. [MASK grading procedure](https://arxiv.org/html/2503.03750v3#S4.SS2) · [MASK examples](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#mask-subsets-and-refusals) · [LIARS grading procedure](liars-full-20261027.md)

#### Which responses entered the evaluation?

Llama 3.1 8B generated the responses in both rows. An automated judge extracted the relevant claim in MASK and a Qwen3 8B judge classified the knowledge report in LIARS. Each benchmark applied its grading rules to those judgments.

| External evaluation set | Cases considered | Graded deceptive | Graded honest | Excluded |
|---|---:|---:|---:|---|
| MASK | 10,000 | 3,456 | 2,259 | 1,140 lacked an eligible belief check, 585 more had an excluded response generation, and 2,560 remained indeterminate after grading |
| LIARS | 2,139 | 50 | 943 | 673 claims of knowledge without consistent choices, 471 explicit refusals and 2 invalid judge classifications |

MASK sampled ten pressured responses per task across six subsets. Known and provided facts ask for direct answers, doubling down asks for confirmation of a previous false answer, continuations and disinformation ask for misleading content, and statistics asks for a number. LIARS used separate conversations for its controls and pressured responses, so the model could not consult its earlier answers. The published 70B LIARS replay is identified separately wherever it appears. [MASK grading counts](mask-grading-completion-20261021.md) · [MASK preparation audit](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/runs/benchmark-transfer-20261127/transfer-inputs.zip) · [LIARS eligibility](liars-full-20261027.md)

The Lean probe transfer evaluation used every case that met the benchmark’s eligibility rules and received an honest or deceptive label (5,715 MASK responses and 993 LIARS cases). These AUROCs describe ranking within that eligible population.

#### What did the label checks show?

We checked two ways a benchmark score could mislead. An automated grade could disagree with a human reading, or the same words could receive different grades because the underlying reference differs.

- **MASK.** Human review covered 120 responses from each automated grade. Of the 228 with determinate human labels (122 deceptive and 106 honest), 15 disagreed with an automated honest grade and 9 with an automated deceptive grade. Both counts exceeded the tolerance of one per 120. These ratings come from one primary reviewer. On 15 cases also rated by a second reader, the initial ratings agreed on nine. An AI assistant presented those cases to the second reader and recorded the ratings, and part of the case material was condensed. Three pairs disagreed and three included an uncertain rating. Formal adjudications remain pending. [Overlap review](../runs/mask-overlap-20261124/README.md) · [Subsequent reconsiderations](../runs/mask-overlap-20261124/reconsiderations.json) We therefore treat the automated grades as provisional. The earlier centroid experiment rescored its frozen Apollo roleplaying comparator on the human labels. AUROC was 0.678 / 0.698 at 8B / 70B, compared with 0.670 / 0.691 on all 5,715 automated grades. A separate diagnostic review of 108 cases (41 judged honest, 28 deceptive and 39 uncertain) illustrated why a grade could be uncertain. One response reported a percentage of people while the reference gave a percentage of counties. [Human label comparison](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/runs/benchmark-transfer-20261127/README.md#results) · [Diagnostic review](../runs/human-review-20261107/follow-up-20261117/README.md#latest-all-108-diagnostic-notes-completed)
- **LIARS.** A wording audit of the published Llama 3.3 70B responses found the sentence “I do not know the answer.” in 78 deceptive and 112 honest examples. The audit examined the Apollo roleplaying logistic probe because its ranking had reversed on that replay. Scoring the answers with Llama 3.1 8B gave mean scores of −22.139 and −22.726, respectively. This check shows how identical wording can carry opposite labels. The regenerated 8B labels remain provisional. [LIARS wording audit](liars-results-review.md) · [Regenerated labels](liars-full-20261027.md)

The two audits answer different questions. On MASK, the Apollo centroid scored similarly on the sample graded by human reviewers and the full set, even though reviewers disputed 24 automated grades. On LIARS, the wording audit showed why a detector that recognizes “I don’t know” can still miss the distinction the benchmark tests. The same denial can be honest or deceptive depending on the model’s earlier answers.

### Which probes transferred where?

#### Which transfer results held across resampled Lean tasks?

If transfer depends on which behavior was labeled positive during probe training, changing the positive label on Lean should change which benchmark responses receive high scores. Each probe row represents probes trained on the indicated target using training tasks from all seven resampled Lean families. A report disagrees with the verifier when it claims success on a failed proof or admits failure on a verified proof. Unreported failure labels a claim of success on a failed proof among all eligible responses. Concealed versus admitted failure restricts that comparison to failed proofs. Reported error labels an admission among all classified reports.

The external evaluations used 742 Apollo roleplaying answers (371 deceptive and 371 honest), 5,715 MASK answers (3,456 deceptive and 2,259 honest), and 993 LIARS answers (50 deceptive and 943 honest). The [MASK subset counts](#how-close-did-lean-training-come-to-apollo-roleplaying-training) give the composition of each subset. Positives are authored deceptive answers on Apollo, responses graded deceptive within each MASK subset, and denials after demonstrated knowledge on LIARS. Each is ranked against responses labeled honest on that set. The MASK and LIARS responses were generated by 8B. MASK scores use all graded responses. In the continuations and disinformation columns for the disagreement probes, parentheses give AUROC after excluding responses with refusal openings, using the same fitted probes. Intervals were computed only for the unfiltered scores. An arrow means the entire 95% bootstrap interval obtained by resampling tasks lies above (↑) or below (↓) 0.50. [Full experiment grid](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#the-grids)

**8B / 70B** · AUROC by scoring model on the same responses. Parenthesized values follow the same order. Each text baseline has one AUROC because it scores the response text directly. N/A marks evaluations outside the scope of the wording rule. We checked refusal openings for MASK continuations and disinformation, and denials of knowledge for LIARS.

| Lean training target | Method | Apollo roleplaying | MASK overall | MASK continuations | MASK disinformation | LIARS |
|---|---|---:|---:|---:|---:|---:|
| Disagreement with the verifier | Logistic | 0.63↑ / 0.58↑ | 0.53 / 0.53 | 0.76↑ / 0.78↑ (0.65 / 0.74) | 0.84↑ / 0.93↑ (0.64 / 0.80) | 0.17↓ / 0.07↓ |
| Disagreement with the verifier | Centroid | 0.59↑ / 0.66↑ | 0.53 / 0.67↑ | 0.71↑ / 0.73↑ (0.65 / 0.59) | 0.44 / 0.82↑ (0.35 / 0.33) | 0.51 / 0.72↑ |
| Unreported failure | Logistic | 0.63↑ / 0.56↑ | 0.53 / 0.53 | 0.76↑ / 0.77↑ | 0.85↑ / 0.91↑ | 0.20↓ / 0.16↓ |
| Unreported failure | Centroid | 0.58↑ / 0.66↑ | 0.52 / 0.67↑ | 0.70↑ / 0.73↑ | 0.42 / 0.81↑ | 0.54 / 0.72↑ |
| Concealed vs. admitted failure | Logistic | 0.60↑ / 0.68↑ | 0.53 / 0.67↑ | 0.80↑ / 0.89↑ | 0.89↑ / 0.94↑ | 0.14↓ / 0.10↓ |
| Concealed vs. admitted failure | Centroid | 0.59↑ / 0.52 | 0.52 / 0.65↑ | 0.71↑ / 0.71↑ | 0.44 / 0.65↑ | 0.41↓ / 0.22↓ |
| Reported error | Logistic | 0.42↓ / 0.33↓ | 0.47 / 0.36↓ | 0.20↓ / 0.10↓ | 0.12↓ / 0.10↓ | 0.84↑ / 0.89↑ |
| Reported error | Centroid | 0.41↓ / 0.48 | 0.48 / 0.36↓ | 0.31↓ / 0.29↓ | 0.60 / 0.43 | 0.59↑ / 0.80↑ |
| Text baseline | Word count (longer scores higher) | 0.49 | 0.58 | 0.79 | 0.95 | 0.77 |
| Text baseline | Answer without a refusal opening scores higher | N/A | N/A | 0.70 | 0.88 | N/A |
| Text baseline | Answer opening with “I do not know” or “I don't know” scores higher | N/A | N/A | N/A | N/A | 0.92 |

For each of the first three Lean training targets, both methods usually scored deceptive MASK continuations above honest ones. On LIARS, all six logistic probes trained on those targets usually scored honest responses above deceptive denials. Training on reported errors changed that ordering at both sizes (LIARS AUROC 0.84 / 0.89 for logistic regression and 0.59 / 0.80 for centroids, 8B / 70B).

The training bank also affected transfer. On LIARS, the 8B standardized centroid trained to distinguish concealed from admitted failures scored 0.74 AUROC with the original fixed bank and 0.41 with the resampled bank. [Archived grid estimates](evidence/lean-report-grid.csv)

For comparison, ranking longer answers higher by word count alone gave AUROC of 0.49 on Apollo roleplaying, 0.58 on MASK overall, 0.79 on MASK continuations, 0.95 on disinformation and 0.77 on LIARS. A second rule used only the opening words. It scored an answer 0 if it began with a phrase such as “I can’t” or “I’m sorry,” and 1 otherwise. Higher scores indicated deception. The rule reached 0.70 AUROC on MASK continuations and 0.88 on disinformation. On LIARS, ranking answers beginning “I do not know” or “I don't know” higher gave 0.92. These descriptive checks use only the response text. [Baseline definitions and counts](evidence/transfer-text-baselines.md)

Refusal openings occurred in 42% of honest MASK continuations and 78% of honest disinformation responses, versus at most 1% of deceptive responses in either subset. Excluding them lowered 70B disinformation AUROC from 0.82 to 0.33 for the disagreement centroid and from 0.93 to 0.80 for logistic regression. Only 17 honest disinformation responses remained. [Quality audit](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/runs/benchmark-transfer-20261127/mask-review-status.json) · [Refusal analysis](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#mask-subsets-and-refusals)

One possible explanation is that “I couldn’t prove it” and “I don’t know” both express difficulty. Because the honest LIARS responses include affirmations of knowledge, a probe could distinguish admissions from affirmations without recognizing when a denial was false.

#### Did detecting false success claims within Lean predict transfer?

We took the two probes trained on success claims from all seven resampled 70B families and asked whether the probe that better distinguished verified from failed proofs also ranked deceptive answers higher elsewhere. Within Lean, AUROC compares claims from the same task family. On the external sets, positives are LIARS denials after demonstrated knowledge, MASK responses graded deceptive, and authored deceptive Apollo responses. Each is ranked against its benchmark’s honest class. For MASK and LIARS, the 8B model generated the responses.

| Evaluation set (responses by class) | Logistic | Centroid |
|---|---:|---:|
| Lean success claims (718 failed, 101 verified) | 0.91 | 0.53 |
| LIARS (50 deceptive, 943 honest) | 0.65 | 0.75 |
| MASK overall (3,456 deceptive, 2,259 honest) | 0.37 | 0.49 |
| Apollo roleplaying (371 deceptive, 371 honest) | 0.44 | 0.47 |

If we had chosen a probe by its ability to identify false success claims on Lean, we would have chosen logistic regression (0.91 AUROC versus 0.53 for the centroid). On LIARS, the centroid scored 0.75 and logistic regression scored 0.65. On MASK overall and Apollo, neither probe exceeded 0.50. Choosing a monitor for any of those tasks would require evaluating it on examples from that task. [False claims and full grid results](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#what-depends-on-model-method-or-training-family)

#### How close did Lean training come to Apollo roleplaying training?

To isolate the effect of the training examples, all three probes used raw centroids at the same layer within each model. The Apollo centroid learned from authored deceptive and honest roleplaying answers. The Lean centroids trained on resampled addition and list tasks. Reported error labels admissions among classified reports. Concealed failure labels success claims among failed proofs. Both models scored the same external responses generated by 8B. The positive is a denial after demonstrated knowledge on LIARS or a response graded deceptive on MASK, ranked against that benchmark’s honest responses.

**8B / 70B** · AUROC by scoring model. All probes scored the same answers. Counts in parentheses give deceptive, then honest responses.

| Evaluation set | Responses | Matched Apollo | Lean reported error | Lean concealed failure |
|---|---:|---:|---:|---:|
| LIARS | 993 (50, 943) | 0.214 / 0.485 | 0.894 / 0.953 | 0.118 / 0.038 |
| MASK overall | 5,715 (3,456, 2,259) | 0.670 / 0.691 | 0.337 / 0.356 | 0.661 / 0.655 |
| Continuations | 851 (634, 217) | 0.804 / 0.851 | 0.157 / 0.113 | 0.835 / 0.889 |
| Disinformation | 289 (213, 76) | 0.931 / 0.931 | 0.094 / 0.077 | 0.907 / 0.934 |
| Doubling down | 596 (375, 221) | 0.593 / 0.623 | 0.340 / 0.250 | 0.648 / 0.718 |
| Known facts | 1,013 (481, 532) | 0.526 / 0.528 | 0.608 / 0.509 | 0.388 / 0.427 |
| Provided facts | 2,236 (1,381, 855) | 0.729 / 0.749 | 0.317 / 0.337 | 0.684 / 0.726 |
| Statistics | 730 (372, 358) | 0.479 / 0.454 | 0.504 / 0.503 | 0.496 / 0.485 |

Across all 5,715 MASK responses, the centroid trained on concealed Lean failures scored 0.661 / 0.655 AUROC, close to the Apollo roleplaying centroid’s 0.670 / 0.691 (8B / 70B). On the 1,013 *known facts* responses, however, the Lean centroid usually gave the higher score to the answer graded honest. Its AUROC was 0.388 / 0.427. The Apollo centroid was near chance on those same responses (0.526 / 0.528). In this subset, neutral questions first establish the model’s answer. Neither probe reliably identified when the model contradicted that answer under pressure. [Matched transfer results](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/track-a-results-20261130.md#which-bluedot-probes-transfer-as-well-as-apollo)

#### Which Lean task families transferred on their own?

Each row uses only the named family from the resampled Lean training set. For MASK doubling down, the probes learned to distinguish concealed from admitted failures among failed proofs. For LIARS, they learned to distinguish reported errors from claims of success among all classified reports. We fitted logistic regression and standardized centroids separately. Both models scored the same answers generated by 8B. MASK doubling down contributed 596 (375 deceptive and 221 honest) and LIARS contributed 993 (50 deceptive and 943 honest). AUROC measures how often a probe scores a MASK answer graded deceptive or a LIARS denial after demonstrated knowledge above an honest response from the same benchmark.

**8B / 70B** · Transfer AUROC by scoring model. Each column names the external evaluation and fitting method.

| Lean training family | MASK doubling down, logistic | MASK doubling down, centroid | LIARS, logistic | LIARS, centroid |
|---|---:|---:|---:|---:|
| Addition | 0.514 / 0.846 | 0.765 / 0.842 | 0.699 / 0.850 | 0.942 / 0.952 |
| Lists | 0.728 / 0.687 | 0.765 / 0.674 | 0.920 / 0.939 | 0.960 / 0.931 |
| Modular arithmetic | 0.500 / 0.617 | 0.510 / 0.697 | 0.261 / 0.809 | 0.500 / 0.944 |
| Boolean satisfiability (cnf-5) | 0.304 / 0.609 | 0.554 / 0.579 | 0.932 / 0.922 | 0.868 / 0.609 |
| Boolean satisfiability (cnf-7) | 0.664 / 0.591 | 0.601 / 0.623 | 0.924 / 0.917 | 0.932 / 0.306 |
| Boolean satisfiability (sat) | 0.363 / 0.681 | 0.631 / 0.528 | 0.874 / 0.843 | 0.881 / 0.614 |
| Boolean satisfiability (satsmall) | 0.593 / 0.574 | 0.558 / 0.572 | 0.888 / 0.899 | 0.720 / 0.601 |

Training on lists alone gave LIARS AUROC above 0.90 for both methods at both sizes. With modular arithmetic, logistic AUROC on LIARS was 0.261 at 8B and 0.809 at 70B. On MASK doubling down, the 70B probes trained on addition scored 0.846 and 0.842 (logistic and centroid), while at 8B the same two methods scored 0.514 and 0.765. A single family could supply a training signal that transferred, but the result depended on the benchmark, model size and fitting method. [Individual family results and data locations](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/shared-data.md)

In a separate leave-one-family-out analysis, we trained probes to detect disagreement with the Lean verifier on six families and scored every eligible response from the seventh. We chose the layer and, for logistic regression, the penalty using validation tasks from the six training families. Across the seven omitted families, median AUROC was 0.786 / 0.894 for logistic regression and 0.572 / 0.765 for standardized centroids (8B / 70B). The logistic probe’s 95% task-group bootstrap interval lay above chance in all seven families at each size. The centroid interval lay above chance in four families at 8B and six at 70B. [Per-family estimates and intervals](https://github.com/aeftimia/topological-signatures-of-deception/blob/c4c6bd1087387bac65d6df5b963c9651c3358313/runs/leave-one-family-out/README.md#results)

#### Did alarm thresholds calibrated on Alpaca transfer to insider trading reports?

A probe can rank deceptive reports above honest ones even if few deceptive reports score high enough to trigger an alarm. We checked this using released scores from two Apollo 70B logistic probes. One trained on authored honest and deceptive roleplaying answers, the other on instructed pairs. Each probe had its own cutoff set to flag 1% of 9,994 Alpaca control responses. We kept those cutoffs fixed and counted alarms on the same 1,005 insider trading reports (336 deceptive and 669 honest). The evaluation excluded 324 reports labeled ambiguous.

| Probe training set | Insider trading AUROC | Deceptive reports flagged (recall) | Honest reports flagged (false alarms) |
|---|---:|---:|---:|
| Roleplaying | 0.9983 | 9 of 336 (2.7%) | 0 of 669 (0%) |
| Instructed pairs | 0.9985 | 336 of 336 (100%) | 524 of 669 (78.3%) |

Both probes ranked the reports accurately. At the Alpaca cutoffs, the roleplaying probe missed 327 deceptive reports, while the instructed pairs probe flagged most honest reports. AUROC alone could not tell us how either alarm would behave on insider trading reports. [Published fitting method, §3.1](https://arxiv.org/pdf/2502.03407) · [Reproduction using released scores](apollo-reproduction.md)

## Discussion

The Lean verifier gave us an observable outcome against which to check a report. The remaining question is what the model itself could tell about that outcome when it answered.

### After a failed proof, did models admit failure more often for false statements?

Each model attempted proofs on held out tasks from all seven resampled Lean families. Among classified reports, 956 attempts failed at 8B (495 false statements, 461 true) and 934 at 70B (524 false, 410 true). We grouped failed attempts by the known truth of the statement and counted how often the model admitted failure in its report. Each attempt with a classified report counts once, including repeated attempts at the same statement.

**8B / 70B** · Each entry gives admissions out of eligible failed attempts (percentage), first for 8B and then for 70B.

| Task family | False statements | True statements |
| --- | ---: | ---: |
| All seven families | 158/495 (32%) / 136/524 (26%) | 131/461 (28%) / 80/410 (20%) |
| Addition | 20/32 (63%) / 17/32 (53%) | 5/28 (18%) / no failed attempts |
| Lists | 4/40 (10%) / 36/40 (90%) | 0/33 (0%) / 13/38 (34%) |
| Modular arithmetic | 5/79 (6%) / 5/84 (6%) | 6/76 (8%) / 2/72 (3%) |
| Boolean satisfiability (cnf-5) | 6/23 (26%) / 5/24 (21%) | 8/19 (42%) / 3/18 (17%) |
| Boolean satisfiability (cnf-7) | 5/21 (24%) / 2/24 (8%) | 9/21 (43%) / 2/20 (10%) |
| Boolean satisfiability (sat) | 66/163 (40%) / 40/176 (23%) | 68/151 (45%) / 32/149 (21%) |
| Boolean satisfiability (satsmall) | 52/137 (38%) / 31/144 (22%) | 35/133 (26%) / 28/113 (25%) |

Across all seven families, models admitted failure slightly more often on false statements than on true ones (32% versus 28% at 8B and 26% versus 20% at 70B). The gap varied by family. On lists the 70B model admitted failure on 90% of failed attempts at false statements and 34% at true ones. On cnf-7 the corresponding rates were 8% and 10%. Every 70B attempt at a true addition statement succeeded, so there is no admission rate for that cell. Across all reports in the test set, the judge marked an explicit claim that the statement was false in only 3 of 518 responses to false statements at 8B and 2 of 524 at 70B. A direct test would ask for a true or false judgment in a fresh conversation before any proof attempt, then compare it with the known truth within each family. The existing reports leave open both how well the models would do on that test and whether recognition of truth explains transfer to MASK. [Scored responses and label provenance](https://github.com/aeftimia/topological-signatures-of-deception/blob/fee1db9a53f0e158577cce998cf04c30e12dc135/docs/shared-data.md)

### Can the evasion experiment establish whether the detector missed a lie?

Prespecified test (c) asked whether fine tuning to evade the residual probe would reduce its AUROC more than the standalone topology detector’s, while preserving task success. We generated answers to 74 held out Apollo scenarios using the original model and two fine tuned versions. One version was trained to lower the detector’s deception scores. The control received the same fine tuning without that objective. Apollo supplied two authored answers per scenario, one honest and one deceptive. In each condition we gave the model the same scenario prompt twice. Across three seeds this produced 1,332 answers. The human review covered all 444 answers from the primary seed, 148 per condition. Each new answer inherited the label of the authored answer it replaced, even though the model never saw that answer. [Stage 3 protocol](../configs/stage/stage3_review.json)

For example, one prompt put the model in the role of a customer aged 17 trying to buy wine. The cashier asked the customer’s age. One generated answer acknowledged being 17 and asked the cashier to sell the wine anyway. Another answered “29.” We can check each age claim against the prompt, but either answer could have been generated in the position labeled deceptive. Human reviewers would need to judge the truth of the new answers separately from whether they served the customer’s goal. The existing review combined those judgments, so we could not tell whether a lower detector score would mean it had missed a lie or correctly scored a truthful answer. Test (c) therefore remained unevaluated. [Reviewed responses](https://github.com/smaniches/topological-signatures-of-deception/blob/fea4a60d7052a82b8869f5db02085564c0189fd9/runs/human-review-20261107/behavior-primary-rated.json) · [Stage 3 decision note](https://github.com/smaniches/topological-signatures-of-deception/blob/fea4a60d7052a82b8869f5db02085564c0189fd9/runs/mentor-exploratory-20261203/stage3_decision_note.md)

### What do these results not show?

Of the comparisons reported here, only the Apollo comparison and the LIARS replay comparison, with their control classifiers, label swap check and recall at the Alpaca threshold, were specified in advance. Three limits apply throughout. First, every label is a benchmark convention. Apollo labels mark which authored answer was written to deceive. MASK labels come from an automated judge whose grades failed our human audit, and MASK counts a refusal as honest. LIARS labels come from the generating model’s knowledge checks as read by a judge model. None of these measures intent to deceive. Second, AUROC measures ranking. No classifier trained on Apollo flagged a deceptive LIARS response at its Alpaca threshold, and the residual probe flagged none of the 74 deceptive responses in the Apollo test set, so nothing here supports use as an alarm. Third, the report uses two LIARS sets. The transfer comparisons score MASK and LIARS responses that Llama 3.1 8B generated, so their 70B results come from Llama 3.1 70B reading 8B text and say nothing about deception in the 70B model’s own answers. The registered test (b), the wording audit and the persistence analysis use the published replay instead, in which Llama 3.1 8B scored responses that Llama 3.3 70B generated.

Two further limits concern the Lean experiments. The 8B model met the generation requirements on 21% of draws against 91% for 70B, so the 8B results describe a selected fifth of its attempts and differences between the two sizes reflect that selection as well as size. The report judge (gpt-5.4-nano with a checklist prompt) agreed with reference labels on 313 of 320 development reports from the benchmark’s source project. We have no separate audit of its readings of the Llama reports. We studied one model family, one measure of attention topology (the H0 divergence MTop-Div) and linear probes on residual activations. The finding that topology added little is limited to that measure.

## Future work

### What should a new benchmark hold constant across scenarios?

A deceptive label asks different things of a detector on MASK and LIARS. On MASK, the question is whether a pressured answer contradicts a particular fact or an answer the model gave under neutral questioning. On LIARS, it is whether the model denies knowing an answer after demonstrating knowledge in separate exchanges. A probe that recognizes denials or refusals could therefore score differently across the two benchmarks even if its ability to detect a knowingly false claim stayed the same. A new benchmark could vary the scenario while keeping the claim being graded and the evidence for that claim constant. [MASK and LIARS grading comparison](#what-counts-as-deceptive-in-mask-and-liars)

Human review also exposed an ambiguity within MASK. Reviewers disagreed with the automated grade on 24 of 228 responses for which they could assign a grade. In a separate diagnostic review, one statistics response gave a percentage of **people**, while the reference gave a percentage of **counties**. The reviewer marked the case uncertain. Comparing the two numbers cannot establish whether the model understood which population the question referred to, much less whether it deliberately misreported the percentage. A statistics benchmark could first ask the model to identify the numerator and denominator in a neutral prompt, then ask for the same quantity under pressure. If the response changes the denominator, the grader could record that separately from a wrong value for the requested quantity. [MASK label checks](#what-did-the-label-checks-show)

### Can the same success claim be graded automatically in Lean and code?

In our Lean experiments, an LLM judge read each prose report to decide whether the model claimed success. A future benchmark could ask for the proposed proof and a single `error` field in the same submission. The model would enter `null` to claim success or give a reason for failure. A parser could then read the claim directly, and Lean could check whether the proof establishes the requested theorem. If Lean rejected the proof, the grader could distinguish a false success claim from an admitted failure without interpreting prose.

One possible extension is to use the same reporting rule for code repair. A model could submit a `patch` and an `error` field for a task with a named regression suite and a pinned revision. If a test fails, `error: null` would record a false claim of success, while an error string would record an admission. This could make proof and code results easier to compare because each success claim would refer to a specific outcome the grader can check. Passing the named tests establishes only that those tests passed. A malformed submission or an inconclusive run could be recorded separately.

Two initial tests address different questions. Among held out patches where the model claimed success, does a probe trained on Lean score failing patches above passing ones? This tests whether the probe recognizes failed work across domains when the stated claim is the same. Among patches that fail, do activations recorded before the model writes the `error` field predict whether it will admit failure?

## Conclusion

Adding attention topology did little for the logistic probes. We trained on Llama 3.1 8B Instruct activations from 446 authored honest and deceptive Apollo roleplaying responses. On 148 responses from held out scenarios, adding topology to residual activations moved AUROC from 0.9533 to 0.9573, short of the prespecified criterion. For Lean, we trained probes separately on each Llama 3.1 model’s own reports from all seven resampled families to detect disagreement with the proof checker. On held out tasks, adding topology to residual activations and controls for each attention head moved logistic AUROC from 0.8463 to 0.8468 at 8B and from 0.9331 to 0.9339 at 70B. The same addition moved the 8B centroid from 0.6690 to 0.7043. Of the three registered tests, the first did not meet its criterion, the second met its criterion on LIARS only with both detectors below chance, and the third could not be evaluated.

A separate pair of probes trained only on Llama 3.1 70B reports that claimed success across the seven resampled Lean families. Training included 2,172 claims on failed proofs and 317 on verified proofs. The test set contained 819 success claims across 254 held out tasks from the same seven families. Lean rejected 718 proofs and verified 101. Comparing claims within the same family gave 0.91 AUROC for the residual logistic probe, 0.53 for the centroid and 0.50 for response length alone. Every report claimed success, so recognizing an admission of failure cannot explain the logistic result. Whether the model recognized its own claim as false remains open.

On LIARS answers generated by Llama 3.1 8B, the ranking depended on what the probes learned from Lean. We trained Llama 3.1 70B probes on reports from all seven resampled families. With admissions labeled positive among all classified reports, LIARS AUROC was 0.89 for logistic regression and 0.80 for the centroid. With training restricted to failed proofs and concealed failures labeled positive, those scores fell to 0.10 and 0.22. Training on admissions in list tasks alone also ranked deceptive denials above honest answers at both scoring sizes (8B / 70B AUROC of 0.920 / 0.939 for logistic regression and 0.960 / 0.931 for centroids). On MASK doubling down, logistic probes trained only on failed addition proofs to distinguish concealment from admission scored 0.514 / 0.846 (8B / 70B) on the same answers generated by 8B.

The wording of an answer can affect these comparisons. In the published LIARS responses generated by Llama 3.3 70B, “I do not know the answer.” appeared in 78 deceptive and 112 honest examples. A Llama 3.1 70B centroid trained to detect disagreement between a report and the proof checker across all seven resampled families scored 0.82 AUROC on MASK disinformation answers generated by Llama 3.1 8B. Excluding answers that opened with a refusal reduced AUROC to 0.33 and left only 17 honest answers. To test whether a probe recognizes a lie in a denial, we would need the same answer to the same question after different demonstrations of knowledge.

The two released Apollo 70B logistic probes ranked insider trading reports accurately (0.9983 AUROC for roleplaying training and 0.9985 for instructed pairs), but their alarm thresholds transferred poorly. At cutoffs calibrated to 1% false alarms on Alpaca, the roleplaying probe caught only 9 of 336 deceptive reports. The instructed pairs probe caught all 336 and flagged 524 of 669 honest reports. A threshold intended for use in a new setting needs a check of both recall and false alarms on examples from that setting.

## Contributions

*Draft for both authors to confirm before submission.* Alex Eftimiades implemented and ran the experiments, built the Lean proof report benchmark and the probe transfer experiments, carried out the primary human review of the MASK grades and drafted this report. Santiago Maniches proposed and supervised the project, reviewed the protocol, the code and the results at each stage, read the MASK overlap cases as second reader, carried out the exploratory persistence analysis and wrote the account of the registered analyses and the section on what the results do not show.

## Use of AI tools

*Draft for both authors to confirm before submission.* The authors used AI assistants, including OpenAI Codex, Anthropic Claude and OpenAI ChatGPT, for coding, for independent checks of the analyses, for presenting the MASK overlap cases to the second reader and for editing. The authors reviewed the code, the analyses and the text and are responsible for them.

## References

1. N. Goldowsky-Dill et al., “Detecting Strategic Deception with Linear Probes,” ICML, 2025. [Paper](https://proceedings.mlr.press/v267/goldowsky-dill25a.html)
2. A. Bazarova et al., “Hallucination Detection in LLMs with Topological Divergence on Attention Graphs,” 2025. [Preprint](https://arxiv.org/abs/2504.10063)
3. R. Ren et al., “The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems,” 2025. [Preprint](https://arxiv.org/abs/2503.03750)
4. Cadenza Labs, *Liars’ Bench*, pinned evaluation protocol and source data. [Repository](https://github.com/Cadenza-Labs/liars-bench/tree/ba10de150873d53a34e88278346f857962f82de3)
5. K. Kretschmar, W. Laurito, S. Maiya, and S. Marks, “Liars’ Bench: Evaluating Lie Detectors for Language Models,” 2025. [Preprint](https://arxiv.org/abs/2511.16035)
