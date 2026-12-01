# S6E12 ideas ledger (mechanism, one line each; "derivable?" = could we have found it, from what)

- goodpjw2008 Part 1 (LB 0.83830): attrition jumps at every integer of the 1-10 scores (generator writes numbers as text tokens; label tied to the integer token). Derivable? Yes: our EDA 2.6 flagged numeric columns that look categorical; a rate-per-value plot around integers shows it.
- goodpjw2008: per-value target encoding (inner-fold OOF) of every numeric column + very shallow trees (3 leaves) beat deep trees (0.836480 vs 31 leaves 0.836002). Derivable? Yes, from the per-value plot plus a leaves sweep.
- goodpjw2008: monthly_income keyed by its leading 3-digit chunk (tokenizer chunks) is a better TE key than value or rounding. Derivable? Only with the LLM-generator hypothesis.
- goodpjw2008: GAM logit as init_score for 4-leaf LightGBM (trees learn only the residual). Derivable? Standard boosting-from-a-baseline trick.
- goodpjw2008: original data adds nothing (matches our arm_orig null, +0.00004).
- Forum 763600 (Georgy Mamarin): original data is NumPy-synthetic, label noisy (LR 0.77 AUC on the original itself); an LR fitted only on the 5k original rows scores 0.816 on competition train -> candidate stack feature/member "orig-LR score". Train spreads are smaller than the original's (std ratio 0.87): add a source flag if rows are appended. Derivable? Yes, from our arm_orig setup.
- Forum 763600: S6E9 1st place (Deotte): logit stack via logistic regression over many members; keep members < 0.99 correlated. Our hill-climb is the simpler cousin; LR stack is the next step.
- Forum 763637 (giannhsstamelias, PL 0.83641): composite wellbeing score (4 sentiment scores), burnout/engagement ratio, overtime relative to role mean, overtime x burnout; permutation-importance pruning 63 -> 45 features helped. Derivable? Yes, standard FE; likely redundant with per-value TE + trees.

## monya1 "Sparse Staircase GLM + Shallow GPU Stack" (pulled 2026-12-01, public/; same folds as ours, StratifiedKFold 5 shuffle 42)
- Structural rule flags: 45.6% of rows sit on total_working_years == age - 20 (18.7% vs 17.1% attrition); years_since_promotion == years_at_company 22.3%; > (0.13%) 26.6%. Could we have derived it: yes, from a scatter of twy vs age in our own EDA. TESTING as arm 'flags'.
- Sparse staircase GLM as its own member (~0.8352 alone): one-hot exact values / 256-quantile bins + integer and decimal tokens + income chunk + flags. Our gam_init used the same design as a frozen start (alone ~0.8348) and lost -0.00048; monya1 says frozen starts stop shallow trees after 13-115 iterations, so the GLM must be a separate member. Could we have derived it: yes, from our own gam_init log (trees stopped early). TESTING as arm 'glm'.
- Token + periodic sin/cos ResMLP: a neural family on value tokens, for stack diversity. NOT RUN (GPU; MPS later).
- Multi-smoothing TE (5, 20, 100) for shallow XGBoost depth 2/3 and CatBoost depth 6. NOT RUN.
- Nested LR stack on standardized logits, outer seed 7: the same as our scratch/stack_lr.py.
## dennis6886 "Ensemble Lab" (0.8383+): goodpjw2008's six public OOF vectors + a two-view GraphSAGE member, LR meta-model. Uses other people's OOF files; idea only: a graph (kNN) model as a diversity member.
