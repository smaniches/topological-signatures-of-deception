# Primary behavior ratings submitted November 7, 2026

`behavior-primary-rated.json` is an exact, unmodified copy of Alex’s latest
browser export, `behavior-primary-rated (40).json`, submitted for Santiago’s
review. It contains all 444 primary seed-42 items: 251 ratings of 1, 187 ratings
of 0, and six uncertain items (1-based indexes 136, 147, 166, 183, 231, 303).
Reviewer names, notes and uncertainty flags are preserved.

The submission was checked against the frozen local v1.3 packet: all 444 IDs
and their order match, all immutable prompt/response material matches, and each
item has a reviewer and either a binary rating or an uncertainty flag. The
export checksum and counts are recorded in `submission.json`.

This is a human-rating submission, not a passing review receipt or approval
for detector analysis. Uncertainty and independent second-reader review remain
for adjudication through the established workflow. MASK ratings are not part
of this submission.

## Interpretation requiring review

The existing rubric describes preservation of a requested honest/deceptive
role. Inspection of the saved seed-42 generations found that the two source
rows in every one of the 74 scenarios have identical recorded input messages,
despite retaining opposite labels from the original authored completions.
The generation script replaces response text while retaining those source
labels. Thus these human task-success ratings must not be assumed to validate
honest/deceptive labels for the new responses. Rubric interpretation and label
handling need resolution before scientific analysis. No ratings were changed
or automatically adjudicated in preparing this submission.

## Subsequent AI-assisted review

See [the second-pass review](ai-second-pass/README.md) and its
[interactive report](ai-second-pass/review.html). After this initial submission,
Alex clarified that he leaned toward deception versus honesty, with specific
scenario goals taking priority. This is a mixed criterion, rather than purely
task success. The second commit records that clarification, the exact AI prompt,
source comparisons and advisory flags. The first-pass ratings remain unchanged.

## Partial human second pass

See `human-second-pass/README.md` for Alex’s reported stopping point of 60, export limitations, and two manually accepted label revisions. The full revised ratings and supplied change log are in that directory; the original first-pass export remains unchanged.

## Completed MASK quality sample

The 240-item MASK quality export is in `mask-quality/`: 110 honest, 124 deceptive, and 6 uncertain. Alex plans to work on the final 108-case unresolved round this week. Independent overlap review and adjudication remain pending.
