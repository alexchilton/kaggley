# S6E12 ideas ledger (mechanism, one line each; "derivable?" = could we have found it, from what)

- goodpjw2008 Part 1 (LB 0.83830): attrition jumps at every integer of the 1-10 scores (generator writes numbers as text tokens; label tied to the integer token). Derivable? Yes: our EDA 2.6 flagged numeric columns that look categorical; a rate-per-value plot around integers shows it.
- goodpjw2008: per-value target encoding (inner-fold OOF) of every numeric column + very shallow trees (3 leaves) beat deep trees (0.836480 vs 31 leaves 0.836002). Derivable? Yes, from the per-value plot plus a leaves sweep.
- goodpjw2008: monthly_income keyed by its leading 3-digit chunk (tokenizer chunks) is a better TE key than value or rounding. Derivable? Only with the LLM-generator hypothesis.
- goodpjw2008: GAM logit as init_score for 4-leaf LightGBM (trees learn only the residual). Derivable? Standard boosting-from-a-baseline trick.
- goodpjw2008: original data adds nothing (matches our arm_orig null, +0.00004).
