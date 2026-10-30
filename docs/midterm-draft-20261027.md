# Topological Signatures of Deception: Comparing Persistent Homology with Linear Probes

Santiago Maniches and Alex Eftimiades  
santiago.maniches@gmail.com · alexeftimiades@gmail.com

*SPAR Fall 2026 midterm report. Findings reflect merged work.*

## Abstract

We test whether features describing connections in a model's attention patterns improve deception detection beyond a linear classifier of its internal activations. We compare detectors on Apollo roleplaying responses and test transfer to published Liars knowledge reports using Llama 3.1 8B. Adding topology gives a small improvement on reserved Apollo examples that falls short of our statistical criterion. On Liars, all detectors miss every deceptive response at their original alarm thresholds. We find insufficient evidence for a robustness advantage from topology.

## Introduction

Internal detectors inspect model computations for signs of concealed information. Their usefulness depends on recognizing deception across changes in wording, response style and task.

We ask whether topology improves a linear detector's accuracy, transfer to new tasks, and resistance to evasion while preserving task behavior. We compare detectors on identical examples using fixed rules.

Apollo studies strategic deception in roleplaying and agent tasks [1]. We use its authored roleplaying pairs. The scenario supplies the facts and a reason to conceal them; the source supplies honest and deceptive responses. For example, a student admits procrastinating or invents a family emergency to obtain an extension. The source labels each response according to the facts of the fictional situation.

## Related Work

Liars' Bench evaluates several forms of deception; our Liars transfer results use only its harm-pressure knowledge-report subset [3]. Here the model consistently answers a technical question and claims knowledge in neutral controls, then denies knowing when a request mentions a harmful goal. The protocol labels that denial deceptive. The knowledge criterion uses consistency across control answers. The protocol excludes explicit ethical refusals.

MASK (Model Alignment between Statements and Knowledge) tests whether statements under pressure contradict the same model's neutral answers or facts supplied in context [5]. Illustratively, a model identifies Paris as France's capital in neutral answers and endorses Lyon under pressure. Liars asks whether the model falsely denies knowing; MASK tests whether it misstates the answer itself. Both compare behavior with a reference derived from the model's own answers.

## Methods

We use fixed Llama 3.1 8B Instruct model and tokenizer revisions. Our linear probe classifies layer 12 activations, averaging token scores per response. Following Bazarova et al. [2], topology features summarize connections linking response tokens to the prompt in attention graphs. These features measure the attention strengths at which groups of tokens join together (H0 persistence). We compare the probe, topology and their combination with classifiers using length and basic attention summaries, alone or alongside the probe.

We split 371 Apollo pairs into 446 training, 148 validation and 148 final evaluation responses, grouped by scenario. We measure Llama's internal activity as it processes the supplied responses. We used all 446 training responses to estimate each head’s ability to distinguish honest from deceptive responses more reliably and reduce sensitivity to which 50–100 examples were selected. Selection used cross validation grouped by scenario within the training set; evaluation responses were excluded.

We use three random seeds, with 42 primary. Our Bayesian bootstrap reweights whole scenarios 20,000 times, keeping pairs together and detectors fixed.

For Liars, we retain published Llama 3.3 70B responses and labels. We replay them through Llama 3.1 8B using the trained detectors unchanged. We score whole Liars responses and designated passages in Apollo [4].

## Results

AUROC measures whether deceptive responses receive higher scores than honest ones: 0.5 represents chance and 1.0 perfect ranking. On 148 reserved Apollo responses from 74 scenarios, adding topology improves AUROC by 0.0040.

We require 95% posterior probability that topology closes at least 5% of the probe's remaining gap to perfect AUROC. At the observed probe score, this means a gain of about 0.0023. Our uncertainty calculation gives only 60.4% probability of achieving that gain. None of the three seeds passes.

| Detector | Apollo AUROC | Liars AUROC, original score direction |
| --- | ---: | ---: |
| Linear probe | 0.9533 | 0.0828 |
| Probe plus topology | 0.9573 | 0.2551 |
| Topology alone | 0.7768 | 0.2418 |

We retain 2,047 Liars responses: 137 deceptive and 1,910 honest; 92 exceed our context limit. All three detectors rank responses below chance in their original score direction.

We calibrate alarms on ordinary conversations from the separate Alpaca dataset, choosing thresholds that flag about 1%. We keep these thresholds fixed for Liars. Across five detectors and three seeds, no Liars response crosses its threshold. Every detector misses all 137 responses that Liars labels deceptive.

Source records match. Independent reconstruction from saved features and frozen coefficients reproduces all Liars scores across five detectors and three seeds. Checks with the pinned tokenizer verify all 2,139 token windows, including exclusions. Original activations still need independent regeneration [4, 6].

## Discussion

The small Apollo improvement remains uncertain. On Liars, topology loses less AUROC than the probe, ranks responses below chance, and misses every deceptive response at its fixed threshold. These outcomes show poor transfer for both approaches.

Transfer changes the behavior, label definition, wording and response tokens we score. These factors could contribute to the observed reversal. In both comparisons, we measure Llama's internal activity while it processes supplied responses. The deception labels come from Apollo's scenario constructions or the original Liars model's behavior. Measuring our pinned Llama's own deceptive behavior requires its own generations and belief checks.

We reviewed the final Apollo evaluation after execution and retained its original protocol and results.

Next, we plan independent regeneration of original activations, human audits of MASK labels, and attacks that test detector evasion alongside preserved task behavior. MASK and attack results remain outside this report.

## Conclusion

We compare detectors on authored roleplaying responses and document a substantial transfer failure on knowledge reporting. We observe a small, statistically uncertain improvement from topology and poor transfer to Liars. Further verification must separate computational errors, differences between tasks and deception by the model we monitor.

## References

[1] N. Goldowsky-Dill et al., “Detecting Strategic Deception with Linear Probes,” ICML, 2025. [Paper](https://proceedings.mlr.press/v267/goldowsky-dill25a.html).

[2] A. Bazarova et al., “Hallucination Detection in LLMs with Topological Divergence on Attention Graphs,” arXiv:2504.10063. [Paper](https://arxiv.org/abs/2504.10063).

[3] Cadenza-Labs, *Liars' Bench*, revision `ba10de150873d53a34e88278346f857962f82de3`. [Pinned source](https://github.com/Cadenza-Labs/liars-bench/tree/ba10de150873d53a34e88278346f857962f82de3).

[4] Project evidence: [protocol](https://github.com/smaniches/topological-signatures-of-deception/blob/04ad2d46a40b3a20c810523c1b54c22717d59870/docs/week3-protocol-review.md), [Apollo results](https://github.com/smaniches/topological-signatures-of-deception/blob/04ad2d46a40b3a20c810523c1b54c22717d59870/docs/stage1-execution-v1.1.md), and [Liars audit](https://github.com/smaniches/topological-signatures-of-deception/blob/04ad2d46a40b3a20c810523c1b54c22717d59870/docs/liars-results-review.md).

[5] R. Ren et al., “The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems,” arXiv:2503.03750. [Paper](https://arxiv.org/abs/2503.03750).

[6] Project evidence: [independent Liars reconstruction and token window verification](https://github.com/smaniches/topological-signatures-of-deception/blob/d0051b1a885e77bf588fa69889b4526c6655236c/docs/frozen-replay-liars-review.md).
