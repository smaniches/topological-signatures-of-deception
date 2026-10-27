# MASK execution and coverage: review scope

This PR implements the completed generation/grading pipeline and reports its
execution evidence. It does not require TransformerBridge or migrate the legacy
loader. Pressured responses and belief checks come from the pinned Llama 3.1 8B;
API models only grade. Pinned Qwen grading is supplementary and reproducible.

The durable Batch ledger reserves cost before submission, reconciles exact
membership, preserves ambiguous paid requests, and releases only confirmed
unexecuted credit-denied requests. The cache-only coverage audit reproduces all
10,000 frozen labels without API calls. See mask-grading-completion-20261021.md
and mask-coverage-20261021.md for counts, limitations and small report paths.
Raw responses, judgment caches, credentials and private source correspondence
are not included. Historical report paths refer to ignored execution archives.

Human label review is still pending. Script 28 rejects incomplete or unbound
review evidence; its optional versioned review path additionally requires a passing receipt
from the separately proposed review tooling. No MASK detector extraction,
scoring, fitting or scientific label-accuracy claim is part of this PR. Review
materials and a subsequent analysis do not become approved merely by merging
the generation/grading implementation.

## Provenance audit follow-up — October 23

Preparation now snapshots the source commit before reading/writing execution
artifacts and rejects an unversioned/dirty checkout. A real subprocess fixture
uses six parquet files, real content hashes and a temporary Git repository;
it verifies the original clean commit survives output creation and committed
source tampering is rejected before any new request file is written. Only
fixture pins are substituted; hashing, source parsing and CLI execution are real.
Archived results retain their original execution provenance and were not rerun
or relabeled at this PR's new tip.

October 26: accept matching v1.3 MASK review receipts as well as historical
v1.2 receipts. The 240-case class-quality sample is unchanged; the new primary
behavior census and small unresolved-category census are prepared separately
in PR #11. Receipt version must match the frozen requirements, and source
hashes and human quality gates remain enforced. No labels or scores changed.

Further October 26 audit: replay preparation rejects duplicate generation IDs,
empty human audits, boolean labels and blank reviewer identities instead of
collapsing rows or treating incomplete evidence as review. Cached grading now
captures its source commit before writing the ledger. Real CLI/parquet/Git and
review-receipt regressions exercise these failures; no paid calls, labels or
saved execution artifacts were changed.
