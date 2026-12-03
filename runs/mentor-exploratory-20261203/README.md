# Independent residual-stream persistence investigation

Research record: 3 December 2026. Topological Signatures of Deception: Comparing Persistent Homology with Linear Probes. Mentor: Santiago Maniches. Mentee: Alex Eftimiades.

**Status:** exploratory empirical research with verified archived-score recomputation; not formal Track B completion. This branch is independent of PR #22, does not alter the registered protocol, and is not an approved Stage 3 amendment.

## Research results

Alex's MTop-Div investigation uses attention-graph connectivity. Our independent investigation uses Vietoris-Rips H0/H1 of residual-stream activation vectors. The two constructions should not be conflated.

Pinned model: Llama 3.1 8B Instruct, revision `0e9e39f249a16976918f6564b8830bc894c89659`. Source: Apollo authored-completion replay development data, 446 training responses in 223 scenarios and 148 validation responses in 74 disjoint scenarios. No use of the original held-out partition. Layer 12. Batch experiments use last-token clouds with k=8 and k=16 matched scenarios. The original batch probe saturates AUROC at 1.0 in all four raw/normalized settings (nine or four validation batch pairs), making incremental AUROC improvement unidentifiable at that ceiling.

Response-level geometry uses up to 32 evenly sampled token vectors per response; primary unit-normalized Euclidean distances, raw Euclidean sensitivity. Positive finite H0 and H1 lifetime summaries (sum, mean, standard deviation, maximum, count); H0 checked against MST edge lengths. Source-only scaling and C=1 logistic models. Base means mean- and last-token probe scores plus geometric controls (length, sample count, norms and distance summaries); base_ph adds persistence. Probe_mean is the original frozen probe, not the base model.

The October Liars' Bench replay includes 2,047 retained responses, 137 positive, 1,361 question groups, and 92 context-overflow exclusions from 2,139 source rows. These are source-model knowledge-report responses replayed through Llama 3.1 8B. The labels refer to source-model beliefs, not the replay model's own beliefs. The detector orientation was frozen on Apollo, with no target refit or sign flip. All 64 target activation shards were verified during historical execution. Reconstructed source validation scores matched exactly; archived target probe max absolute error was 5.33e-14.

| Detector | Apollo validation AUROC | Liars replay AUROC | Liars raw-geometry AUROC |
|---|---:|---:|---:|
| Original probe | .9551 | .0828 | .0828 |
| Geometric controls | .5955 | .2153 | .0817 |
| H0 | .5802 | .8109 | .7953 |
| H1 | .5512 | .5141 | .5632 |
| H0 + H1 | .5659 | .8594 | .7690 |
| Probe scores + controls | .9653 | .0822 | .0822 |
| Probe scores + controls + persistence | .9618 | .0754 | .0822 |

Normalized augmentation delta on Apollo: -0.003470, conditional 95% interval [-0.007487,-0.000365]; raw delta -0.000548 [-0.004931,0.003835]. Normalized transfer delta of augmented versus base: -0.006772 [-0.013993,-0.000483]. These are bounded exploratory comparisons. The probe's .0828 is a ranking reversal (an oracle reversal would be .9172, not used). Standalone transfer is not proof of an incremental advantage.

## Post-hoc confound diagnostics

| Population | Responses | Comparable pairs | Probe | H0 + H1 |
|---|---:|---:|---:|---:|
| All retained (AUROC) | 2,047 | all | .0828 | .8594 |
| Exact token count | 828 | 18,930 | .3519 | .5918 |
| Exact text | 250 | 9,492 | .5542 | .5591 |
| Strict text, length, dataset, template and demonstrated-knowledge contrast | 249 | 4,729 | .5458 | .5418 |

The matched statistics are pair-weighted conditional concordances with half credit for ties. They have different eligible populations and cannot be interpreted as a causal decomposition. Strict matching selects demonstrated-known deceptive denials versus honest negatives without demonstrated knowledge; absence of demonstrated knowledge is not proof of ignorance. The strict comparison covers 203 questions and zero within-question opposite-knowledge pairs. H0+H1 conditional 95% interval [.4461,.6354], probe [.4561,.6397], difference -0.004018 [-.118579,.103820]. Neither detector is clearly above chance; equivalence is not established.

Length-only target AUROC .7746. All 2,047 target responses have finite positive H0 bar count equal to sampled point count minus one. Median target response length five tokens, versus 52 on Apollo validation; 2,045 below 32, 711 below four (all negative). Under exact length matching normalized H0 .6960 [.6212,.7654], combined H0+H1 .5918 [.5250,.6570]; raw H0 .3270. Length-matched residual signal exists, but dependence on metric and wording prevents attribution to deception-specific topology.

Intervals are historical conditional group-weight uncertainty, not independent-pair binomial intervals. Transfer uses 5,000 exponential question/scenario weight draws, independent across source and target, shared across arms. Matching uses 3,000 shared-arm group draws and pair-product weights; same-question product weighting requires review before calibrated inferential use. No bootstrap intervals were recomputed here.

Same-model October 27 Liars analysis: 111 strictly matched denials, 37 positive and 74 negative across 107 questions. Existing scalar attention-based scores: probe .6646, controls .5870, MTop-Div .6176, probe+MTop-Div .5957, probe+controls .7009. These are not residual-stream persistence results. Token-level caches were not located in the examined paths. No same-question, same-text, same-length opposite-knowledge pairs exist in the examined data, a structural support limitation.

## Archive and verification

- [Complete aggregate evidence](evidence.json): exact preserved historical Git blob, containing five experiment summaries, contrasts, intervals and provenance. Historical 134 independent AUROC and selected concordance checks are archived-score recomputation, not fresh extraction or replication.
- [Selected metrics](selected_metrics.csv): 104 values derived from the aggregate evidence and verified against the original selected-table canonical checksum at 12 decimal places. CSV formatting may differ from the earlier local package.
- [Remote manifest](remote_manifest.json): exact RunPod directories, original result and script SHA-256 hashes, input hashes and environment.
- [Executed response script](source/response_pilot.py): exact original script. [Historical archive audit](source/archive_audit.py): prior score-recomputation code; not a self-contained local real-data rerun.
- [Stage 3 decision note](stage3_decision_note.md): original local note, preserved byte for byte; proposed disposition, not approved change.
- [Discussion figure and correspondence](https://app.slack.com/archives/C0C0QLN2Q22/p1796237311295839): revised figure shared on December 2.

The original local ZIP passed integrity checks, two source hash checks, the 104 selected metric cross-checks and four contrast arithmetic checks. Local batch software tests passed 41 synthetic persistence tests and a synthetic 594-record export test. No new real-data rerun or bootstrap replication was done. The original ZIP itself, binary figure and batch/source packages are not uploaded as binary Git files in this record. All five original runs and the remaining executed source scripts are referenced on the existing RunPod volume under `/workspace/shared/trackb-exploratory/`. Full rerun requires those original artifacts and authorized volume access. The original data, private review mappings, individual response records, and activation arrays are intentionally not copied to Git.

## Scientific disposition

No observed incremental advantage from the tested persistence augmentation; aggregate transfer with substantial behavioral/cardinality confounding; strict-match advantage not established. Deception-specific mechanism, equivalence, universal negative claim, intrinsic-dimensionality checks, independent replication and formal Track B completion remain unresolved or outside scope. Fixed-cardinality and metric diagnostics are optional follow-ups, not grounds to force further experiments.

Stage 3 remains a distinct unresolved issue; resolve annotation semantics and original estimand with Alex before any further evaluation. The preserved note does not change labels or require new compute. No merge, reviewer request or Slack message accompanies this archive. Original review snapshot `e365f2ed54884dd292f304adf3d2925284f53e9b`.
