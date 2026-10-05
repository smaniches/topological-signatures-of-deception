# Slide requirements audit

October 5, 2026. Scope: repository evidence for the current review PR, not confirmation of external administrative tasks.

Sources: [Kickoff deck, September 16](https://docs.google.com/presentation/d/1E-rhK9dGDwPnIEycRUn4EJej4Rx0y_OX/edit), slides 4–14; [Week 2 deck, September 24](https://docs.google.com/presentation/d/1Cwpw2RiVfFxVksKVx7swNP0_3A7apGdyuhR5e7zbF5s/edit), slides 3–11.

**October 4 deliverables:** protocol lock/tag and Stage 2 dataset choice. The datasets are selected; the corrected October 5 protocol-v1.0 freezes all three analyses and advance gates; exact future attack execution settings are recorded before training. The table below also includes later project requirements, which are not all October 4 experiment deliverables.

| Requirement | Evidence / remaining work |
| --- | --- |
| Same responses, training partition, labels and masks | Implemented for paired roleplaying; identical inputs to probe and augmentation. Apollo-style matched-token baseline, not exact reproduction. |
| Scenario grouping; ambiguous labels excluded | Versioned 223/74/74 pair split; adapter and grouping tests. Other Apollo datasets are not pooled into this primary comparison. |
| Fixed model, precision, template date, layer candidates | Llama revision pinned, bf16/eager, fixed date; candidates 8/12/16/19 recorded in probe manifest; layer 12 selected on validation. |
| Track A inside forward pass; prompt edges zero; no full-pattern cache | Implemented and extraction/parity checked; response activations stored only at selected layers. |
| All training responses; at most ten heads; grouped five-fold selection | Complete: 446 training responses, fold-local selection/scaling; two heads selected for the main augmentation. |
| Separate probe and Track A monitors | Probe, augmentation and standalone Track A now have matched validation reporting. Standalone monitor freezing/replay and matched held-out reporting are preserved on codex/later-stage-execution; actual held-out scoring has not run. |
| Simple-feature controls and permutation null | Required by kickoff slides 5/6/14. Simple-feature fits complete across all three seeds. Standalone Track A has 1,000 full-selection training-label swaps per seed. This null does not test incremental augmentation gain. Residualization excluded from the protocol; prior runs are historical exploratory results only. |
| Three Stage 1 seeds | All three development seeds complete. Later-branch final runner fits/saves all three seeds before a single held-out read; primary remains 42. |
| Prompt-level intervals and traceability | Fit commit, seed, split and shard hashes recorded. Paired scenario posterior and individual AUC intervals saved in runs/development-posterior. Current detailed development tables include intervals; abbreviated summaries link them. Historical pilots are not final results. |
| Recall at Alpaca-calibrated 1% FPR | Released Apollo 70B Alpaca replay selected. Pinned adapter/masks remain here; frozen-monitor scoring, strict 99th-percentile threshold and grouped recall intervals are preserved on the later execution branch; calibration_config specifies the separate calibration population. Actual feature extraction/calibration is future execution. |
| Versioned split plus SHA-256; regenerating/diffing target | data/splits/stage1_v1.json and SHA-256 manifest committed; make verify-splits regenerates in memory, diffs both canonical/compatibility copies and checks source/hash provenance. Existing 223/74/74 assignment unchanged. |
| Adapter contracts for all Apollo datasets | All six pinned adapters and all eight named slide 9 contract tests implemented; real-tokenizer audit passes 13,421 retained records. See apollo-handoff.md for exclusions and source/PPT differences. Primary paired construction unchanged. |
| CI and main protection | CPU CI covers PRs and the review branch. Before separation, local lint and 155 tests passed (including end-to-end CPU forward/extraction/calibration); current branch checks are recorded in pr-scope.md; all named slide 9 contracts included. Eight-record pinned-8B GPU extraction smoke also passes; see apollo-handoff.md. Upstream main reports protected=false; account has push but no admin permission. Repository owner must enable required check. A PR check can run after the user files the PR. |
| Stage 2 choice, fixed monitors, no retraining | MASK and Liars knowledge-report selected for different shifts; sources/eligibility audited. Two datasets replace the deck's one-dataset plan; test (b) assesses each benchmark separately; neither overrides the other. Generation/grading/scoring not run. |
| Exactly three tests (a), (b), (c) | All three analyses are frozen: (a) relative AUC-gap recovery; (b) per-benchmark relative retention; (c) controlled probe attack with behavior-preservation and relative-resistance gates. A1 diagnostic, A3/control and November 22 A2 fallback specified. Later execution is not due in this PR. |
| Conditional Track B / Stage 3b and week 3/5/7/9/11 gates | Week 3/5/7/9/11 rules frozen in decision_rules.json; optional pilot/expansion/Stage3b order and core-work/time gates explicit. |
| October 4 lock and deviations log | Premature tags replaced by corrected protocol-v1.0 on October 5, with method and scope differences recorded in deviations.md. Do not describe the October 4 date as met. |
| Smoke before scale; compute stopped; no credentials committed | Smoke/parity manifests and RunPod stop record exist. Compute authorization and secret policy should be checked against operational records; this audit does not certify external account settings. |
| Reading notes, personal prior, tracker, project notes, calendar and updates | Not verified by repository evidence. Personal prior must not be reconstructed after results. External notes/tracker updates remain outside this check. |

The required controls/null and three seeds were previously mislabeled optional. They are now run for development. Current detector numbers remain development observations; final Stage 1 claims require the frozen held-out evaluation.

Review boundary: the tag contains the analysis plans and tested implementation handoff, not completed Stage1 held-out, Stage2 generation/scoring or Stage3 attacks. Later execution implementation and its tests have been moved to codex/later-stage-execution; see pr-scope.md. The remaining repository-setting action is owner-only: require the `check` CI status on upstream `main`. Administrative reading/prior/calendar tasks are not asserted complete by this code review.
