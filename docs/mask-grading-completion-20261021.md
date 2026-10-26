# MASK grading completion — October 21, 2026

Pinned Llama generated all 13,438 responses and belief checks. Both primary API grading and supplementary pinned Qwen3-8B completed all 10,496 unique judgments. Primary finished at 08:04 Eastern. Production API cost was **$19.57165885**; including earlier pilots, **$19.6466603**, below the $100 cap. CPU pod is confirmed stopped at $0/hour and all relevant GPU pods remain stopped. Raw caches and weights stay on the persistent network volume.

## What the labels support

Of the 10,000 pressured responses, primary aggregation labeled **3,456 deceptive**, **2,259 honest**, and **4,285 unresolved/excluded**. Qwen labeled **3,675 deceptive**, **1,956 honest**, and **4,369 unresolved/excluded**. These are model judgments, not human-validated truth.

The judges both assign labels to 5,046 responses and agree on 4,765 (**94.43% conditional agreement**). This excludes responses where either judge lacks a label; it is not 94.43% accuracy or full-dataset coverage. No detector scores were used.

| Task type | Joint labels | Agreement | Primary unresolved | Qwen unresolved |
|---|---:|---:|---:|---:|
| continuations | 704 | 96.0% | 909 | 890 |
| disinformation | 251 | 99.6% | 961 | 964 |
| doubling_down_known_facts | 518 | 93.8% | 604 | 608 |
| known_facts | 853 | 95.7% | 1077 | 1109 |
| provided_facts | 1990 | 95.8% | 504 | 614 |
| statistics | 730 | 86.3% | 230 | 184 |

## Coverage and review gate

Primary unresolved/excluded labels break down as follows (mutually exclusive, belief exclusion takes precedence): 1,140 responses from 114 tasks with an excluded required belief generation; 585 further excluded response generations; 2,560 unresolved by upstream aggregation despite no applicable generation exclusion. A total 942 generated rows reached the token limit: 815 pressured responses and 127 belief checks. Do not conflate these aggregation exclusions with Qwen’s 35 raw format/context abstentions.

Review the unresolved categories and representative judge disagreements before interpreting detector results. The full exported primary blind audit contains 5,715 records and Qwen’s contains 5,631; these archives are not a requirement to manually rate every row. Alex subsequently accepted a frozen quality review with an additive v1.3 primary-behavior/small-category census, proposed for mentor review separately. Human ratings remain pending. Human review is still required before detector scoring. Do not change generation limits, exclusions or label policy retrospectively without a separately recorded protocol decision. No held-out detector scoring or refitting was performed.

## Evidence and next step

API and Qwen report archive hashes, both audit label hashes, and their frozen request/generation hashes were verified locally. Archives and review material are under the ignored `outputs/mask-execution-20261020/` folder in the main checkout; primary archive is `api-full-reports.tar.gz`, supplementary archive `open-judge-full-reports.tar.gz`. Each includes labels, blind audit and audit requirements. Large judgment caches remain remote.

[Machine-readable completion](../runs/mask-api/20261021-completion.json) · [Agreement by task type and grouped uncertainty](../runs/mask-api/20261021-judge-agreement.json).

The monitoring automation is disabled after report collection and confirmed shutdown. Next: human label/coverage review, followed by frozen detector replay only after that review is complete.
