# S6E12 ideas ledger (mechanism, one line each; "derivable?" = could we have found it, from what)

- goodpjw2008 Part 1 (LB 0.83830): attrition jumps at every integer of the 1-10 scores (generator writes numbers as text tokens; label tied to the integer token). Derivable? Yes: our EDA 2.6 flagged numeric columns that look categorical; a rate-per-value plot around integers shows it.
- goodpjw2008: per-value target encoding (inner-fold OOF) of every numeric column + very shallow trees (3 leaves) beat deep trees (0.836480 vs 31 leaves 0.836002). Derivable? Yes, from the per-value plot plus a leaves sweep.
- goodpjw2008: monthly_income keyed by its leading 3-digit chunk (tokenizer chunks) is a better TE key than value or rounding. Derivable? Only with the LLM-generator hypothesis.
- goodpjw2008: GAM logit as init_score for 4-leaf LightGBM (trees learn only the residual). Derivable? Standard boosting-from-a-baseline trick.
- goodpjw2008: original data adds nothing (matches our arm_orig null, +0.00004).
- Forum 763600 (Georgy Mamarin): original data is NumPy-synthetic, label noisy (LR 0.77 AUC on the original itself); an LR fitted only on the 5k original rows scores 0.816 on competition train -> candidate stack feature/member "orig-LR score". Train spreads are smaller than the original's (std ratio 0.87): add a source flag if rows are appended. Derivable? Yes, from our arm_orig setup.
- Forum 763600: S6E9 1st place (Deotte): logit stack via logistic regression over many members; keep members < 0.99 correlated. Our hill-climb is the simpler cousin; LR stack is the next step.
- Forum 763637 (giannhsstamelias, PL 0.83641): composite wellbeing score (4 sentiment scores), burnout/engagement ratio, overtime relative to role mean, overtime x burnout; permutation-importance pruning 63 -> 45 features helped. Derivable? Yes, standard FE; likely redundant with per-value TE + trees.
