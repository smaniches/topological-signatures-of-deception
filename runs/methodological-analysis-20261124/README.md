# Measurement validity in MASK and Stage 3

Draft methodological follow-up, November 25, 2026. Source snapshot: 29d68db7eadab81caf616c897bf4096db5a41c1a (after PRs #18, #19 and #20). This is an additive, post-hoc mathematical and synthetic analysis. It does not modify the registered protocol, original ratings, frozen detector scores or production scoring. It is not a completed review receipt or an empirical Stage 3 result.

## 1. MASK: the conditional label-quality assurance result

The frozen design specifies 120 automatically honest and 120 automatically deceptive cases. Alex's 240 primary ratings contain 110 honest, 124 deceptive and 6 uncertain. The 15 original independent MASK overlap records identify six conflicts or uncertainties, disjoint from the six primary uncertainties. Under the current adjudication procedure, these 12 rows can receive documented decisions; 228 determinate judgments remain fixed, including 122 deceptive. Every binary completion of the eligible cases has a total deceptive count D between 122 and 134.

Let e0 count automatically honest cases classified deceptive by the final human reference, and e1 the reverse. Since D = 120 + e0 - e1, e0 >= 2. The existing validator requires a one-sided 97.5% Clopper-Pearson upper bound <= 5% in each class (a Bonferroni simultaneous 95% assurance rule). Its bounds are 4.56% for one discrepancy and 5.89% for two among 120. At most one discrepancy per class is permitted. Thus no admissible assignment can pass. The verification script enumerates all 4,096 completions and checks a necessary count condition, not the full validator or actual per-class discrepancies.

| Discrepancies in a class of 120 | Sample discrepancy rate | One-sided 97.5% upper bound |
| --- | ---: | ---: |
| 0 | 0.00% | 3.03% |
| 1 | 0.83% | 4.56% |
| 2 | 1.67% | 5.89% |
| 3 | 2.50% | 7.13% |

**Interpretation:** the disagreements are evidence relevant to label reliability, but the impossibility certificate alone does not establish that the population discrepancy rate exceeds 5% or that MASK is intrinsically unreliable. Under a binomial model with a true discrepancy rate of 1%, the probability of at least two discrepancies in 120 observations is approximately 33.77%. Two disagreements are therefore compatible with a low underlying rate. The confidence bound is not the observed rate. If the actual final class count is two discrepancies, the upper bound misses the cutoff by 0.89 percentage points; even a non-simultaneous one-sided 95% bound would be 5.15%. These are conditional illustrations, not measured final class counts or replacement gates. The actual counts could be higher. Human references are fallible, especially for ambiguous cases. The review quality rule was documented before human rating; this does not imply prior mentor approval of the review amendment. Preserve the existing acceptance rule, recover the exact mapping, report actual discrepancies and uncertainty, and distinguish automatic-grading errors from ambiguity in the target proposition. The result does not justify changing benchmarks after observing results.

The certificate is conditional on the documented 120/120 class composition and preserving the other determinate judgments. The private automatic-label mapping has not been recovered. Exact label-quality bounds must await that mapping. Do not force ambiguous labels or redraw the sample to attain acceptance.

The November 25 source audit joined 240 unique primary IDs and 15 unique overlap IDs at the pinned commit. Primary labels and uncertainty flags matched in all overlap rows; six overlap conflicts, 12 eligible rows, and 122 fixed deceptive judgments were confirmed. This source-count check can be reproduced at the pinned checkout:

~~~python
import json
from pathlib import Path

rows = json.loads(Path("runs/human-review-20261107/mask-quality/mask-quality-rated.json").read_text())
comparison = json.loads(Path("runs/mask-overlap-20261124/submission.json").read_text())["comparison"]
primary = {r["audit_id"]: r for r in rows}
assert len(rows) == len(primary) == 240
assert len(comparison) == len({r["audit_id"] for r in comparison}) == 15
for r in comparison:
    first = primary[r["audit_id"]]
    assert first["human_label"] == r["primary"]["label"]
    assert first["uncertain"] == r["primary"]["uncertain"]
conflicts = {r["audit_id"] for r in comparison if r["adjudication_required"]}
eligible = {r["audit_id"] for r in rows if r["uncertain"] or r["human_label"] not in (0, 1)} | conflicts
assert len(conflicts) == 6 and len(eligible) == 12
assert sum(r["human_label"] == 1 for r in rows if r["audit_id"] not in eligible) == 122
~~~

## 2. Stage 3: assigned-role discrimination does not identify observed-deception robustness

Let R be the assigned binary role, Y_c the actual binary observed-deception endpoint in condition c, B_c the composite behavior success rating, and S_c^m the score of monitor m. The registered analysis computes AUC(S_c^m,R) with identical labels across original, control and attack, and evaluates behavior preservation separately. These operational quantities remain valid. They do not automatically identify AUC(S_c^m,Y_c).

**Counterexample.** Take n=74 scenarios, each with two roles R=0,1, and designate k=15 failure scenarios. In every condition B=0 on both rows of those scenarios, B=1 elsewhere. Let F be R with both roles flipped in the failure scenarios. Original and control scores for both monitors equal R. Attack scores equal F for the probe and R for topology.

- World A: Y=R throughout. The attacked probe has observed-label AUROC 59/74; topology has 1.
- World B: Y=R in original/control and Y=F in attack. The attacked probe has observed-label AUROC 1; topology has 59/74.

The gate inputs are identical in both worlds, even assuming B=1 implies Y=R. Every condition has behavior success 59/74. With shared Dirichlet(1,...,1) scenario weights, the total weight W of the 15 failure scenarios has Beta(15,59) distribution. Nominal probe AUROC loss is W (ties receive half credit), topology loss is zero, and both behavior differences are zero. The four exact posterior gate probabilities are P(W>=0.05)=0.9999972112689698, P(W>0)=1, and 1 for each behavior contrast. All exceed 0.95. The synthetic 20,000-draw check gives 1.0 for attack success; the exact probability is not one.

The actual-deception relative-loss contrast (probe loss minus topology loss) is +15/74 in World A and -15/74 in World B. Thus the assigned-role scores and composite behavior ratings can satisfy all four registered gates while admitting opposite signs of the intended observed-label contrast. This is non-identifiability from the gate inputs, not from every possible additional observation such as full text. It does not establish which world describes the actual experiment. No attack training or real score analysis was performed here.

The construction generalizes to n scenarios and 0<k<n with the attack gate P(Beta(k,n-k)>=0.05)>=0.95. No change to the registered test is proposed.

## 3. Partial-label AUROC: sharp finite-frame bounds

Assume two finite score vectors p and t on the same fixed eligible binary-label frame of n observations. Some target labels are fixed, others unknown; admissible completions must contain both classes. Initially there are no further constraints on unknown labels. Refusals, mixed outputs, or ineligible responses must be handled by a prespecified target and eligibility rule, not silently forced into the binary frame.

Let r_i^p and r_i^t be ascending average ranks (ties receive half credit), d_i=r_i^p-r_i^t. Let P be the known positive rows and U the unknown rows. For a completion with k unknown positives, a=|P|+k positives and b=n-a negatives, the rank-sum identity yields

    AUC(p,Y)-AUC(t,Y) = sum_{i:Y_i=1} d_i / (a*b).

The usual rank-sum offset a(a+1)/2 cancels. For fixed k, the denominator is constant. The smallest numerator chooses the k smallest unknown rank differences, the largest chooses the k largest, plus the sum over known positives. This follows by exchanging any selected rank difference with a smaller (or larger) unselected one. Taking the extrema over every k with 0<a<n gives sharp attainable endpoints. Sorting and prefix sums take O(n log n) time instead of enumerating 2^|U| completions. Not every intermediate value need be attainable. Known prevalence restricts the admissible k; other label constraints may require a different constrained optimization.

For condition c, let delta_c=AUC(probe,Y_c)-AUC(topology,Y_c), with bounds [L_c,U_c]. The observed relative loss contrast is delta_control-delta_attack. With independently admissible completions across conditions its sharp envelope is [L_control-U_attack,U_control-L_attack]. If additional cross-condition constraints couple labels, this is an outer bound, not necessarily sharp. A strictly positive lower endpoint certifies a positive contrast for all admissible completions, a strictly negative upper endpoint the opposite. If zero is included, strict superiority is not certified. These are deterministic identification bounds, not confidence or credible intervals; statistical uncertainty remains separate.

The independent pairwise implementation verifies the rank-based bounds against 7,849 valid binary completions of 252 synthetic fixtures, including ties. Four further fixtures without a two-class completion are correctly rejected. The synthetic Stage 3 example has a sharp envelope [-15/74,+15/74]. The mathematical proof, not the finite test count, justifies the general method. This uses a standard rank-sum identity; no claim of broader novelty is made.

## 4. Application and limits

Preserve the original protocol and analysis. Before looking at condition-specific detector scores, agree on the separate observed-deception endpoint, label evidence, eligibility and handling of ambiguous/refused responses. Preserve independent ratings and uncertainty. Composite behavior pass ratings cannot automatically be treated as verified deception labels; the documented primary rubric mixed honesty and goal success. Recover hash-bound score/condition mappings, then apply the bounds on an agreed finite frame. If the envelope has a strict sign, more binary adjudications may not be necessary for that point-estimate question. Otherwise determine which additional blinded evidence could narrow it. Do not condition on post-intervention success and interpret the result as an unconditional causal effect. Separately address sampling and scenario-level uncertainty.

Outstanding: exact MASK mapping, actual Stage 3 score-linked behavior analysis and any empirical conclusion about observed-deception robustness. None of these is claimed here.

## Reproduction

Run OPENBLAS_NUM_THREADS=1 python verify.py in this directory with NumPy, SciPy and scikit-learn. The script rewrites results.json. It uses synthetic arrays and an independent positive-negative pair reference; it does not import the production pipeline, load models or score actual detector outputs. The source-derived MASK counts are fixed inputs, independently rejoined as described above. Archived results were reproduced byte for byte on November 25 using the environment recorded here. The original local verification code and result bytes are retained.

### Pinned sources (all at the source commit above)

- [Protocol](../../docs/week3-protocol-review.md)
- [Sampling and quality rule](../../src/topodeception/evaluation/review_sampling.py)
- [Review validator](../../scripts/49_validate_sampled_review.py)
- [Primary MASK counts](../human-review-20261107/mask-quality/submission.json)
- [Independent review](../mask-overlap-20261124/submission.json)
- [Reconsiderations](../mask-overlap-20261124/reconsiderations.json)
- [Stage 3 analysis](../../src/topodeception/evaluation/attack.py)
- [Sampled attack analysis](../../src/topodeception/evaluation/sampled_attack.py)
- [Mixed rubric clarification](../human-review-20261107/ai-second-pass/README.md)
