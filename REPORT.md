# LendingClub Policy Optimization — Summary Report

## Data & Preprocessing
- Source: LendingClub accepted loans 2007–2018Q4 (`accepted_2007_to_2018Q4.csv`).
- Filtering: completed-ish outcomes; targets mapped `{Fully Paid:0, Charged Off/Default/Late(31-120)/policy Charged Off:1}`.
- Reward: approve => `+ int_rate% * loan_amnt` if fully paid, else `-loan_amnt` (deny would be 0, though not present in data).
- Features: 23 business-relevant fields (loan terms, credit, income, utilization, purpose, geography, application type).
- Processing: median/mode imputation, one-hot for categoricals (dense), scaling for numerics. Artifacts in `artifacts/processed_300k/`.

## Supervised Model (MLP)
- Setup: PyTorch MLP, class weighting (pos_weight=3.0), 3 epochs, batch 512.
- Metrics (300k sample, 60k test):
  - Test AUC: 0.7181
  - Test F1 @0.5: 0.4453 (precision 0.363, recall 0.575 for default class)
  - Best-threshold F1: 0.4494 at threshold ≈ 0.4561
- Policy interpretation: approve if predicted default prob < chosen threshold (e.g., 0.456 → balances recall/precision).

## Offline RL (Discrete CQL)
- MDP: state = preprocessed features; action ∈ {deny, approve}. Logged data only contains approve; terminals single-step.
- Dataset: same 300k sample; rewards as above.
- Algo: Discrete CQL (d3rlpy), batch 512. Example 1-epoch run reports estimated policy value (mean Q over test approvals) ≈ 67.6. Policy saved to `artifacts/cql_policy.d3`.
- Note: Lacking logged denies, the policy is effectively learning conservative Q-values on approve-only data; adding synthetic denies or propensities would improve identifiability.

## Comparison & Insights
- Metrics: AUC/F1 suit the classifier (ranking/separation, balance of precision/recall). For RL, estimated policy value reflects expected return under the learned policy.
- Divergent decisions: RL may approve some higher-risk profiles if expected interest *amount* outweighs loss, while the classifier focuses solely on default likelihood.
- Classifier strengths: calibrated risk estimates, interpretable thresholds, straightforward deployment. Weakness: ignores profit magnitude.
- RL strengths: directly optimizes return; can trade off profit vs loss. Weakness: approve-only logs; OPE confidence limited without denies/propensities.

## Recommended Next Steps
- Supervised: threshold tuning for business KPIs; try focal loss or calibrated probabilities; add cost-sensitive decision rule (profit-aware threshold).
- RL: add OPE/FQE; inject deny examples (e.g., random subsets marked deny with zero reward) to stabilize action-space coverage; consider batch-constrained methods.
- Data: incorporate recovery amounts, fees, time-to-default, and macro features; ensure reliable profit labels.
- Deployment: start with supervised policy + profit threshold; shadow-test RL policy with OPE gating before live trials.

