# LendingClub Policy Optimization

End-to-end workflow for loan approval decisioning on LendingClub accepted-loan data (2007–2018Q4). Includes:
- EDA/preprocessing with Polars + sklearn
- Supervised default prediction (PyTorch MLP)
- Offline RL policy learning (Discrete CQL via d3rlpy)
- Artifacts and reproducibility steps

## Environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Data
Place LendingClub `accepted_2007_to_2018Q4.csv` under `Dataset/archive (1)/accepted_2007_to_2018q4.csv/`.

## Preprocess
Samples, cleans, encodes, scales, and computes rewards.
```bash
python scripts/preprocess.py --sample-size 300000 --out-dir artifacts/processed_300k
```
Outputs: `X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`, `r_train.npy`, `r_test.npy`, `features.txt`, `preprocess.joblib`.

## Supervised model (MLP)
```bash
python scripts/train_supervised.py --data-dir artifacts/processed_300k \
  --epochs 3 --batch-size 512 --pos-weight 3.0
```
Key metrics (300k sample):
- Test AUC: 0.7181
- Test F1 (0.5): 0.4453
- Best-threshold F1: 0.4494 @ threshold ≈ 0.4561
Model saved: `artifacts/supervised_mlp.pt`.

## Offline RL (Discrete CQL)
Single-step MDP with action=approve, reward = +int_rate%*loan_amnt if fully paid, else -loan_amnt.
```bash
python scripts/train_offline_rl.py --data-dir artifacts/processed_300k \
  --epochs 5 --batch-size 512
```
Example run (1 epoch to read out value): Estimated policy value (mean Q over test approvals) ≈ 67.6. Policy saved: `artifacts/cql_policy.d3`. Logs: `d3rlpy_logs/...`.

## Notebooks / Reports
- Pending: 2–3 page report summarizing EDA, models, metrics, policy comparison, and next steps.

## Next Steps
- Add OPE/FQE for RL policy.
- Tune class weights/thresholds or focal loss for classifier.
- Add deny-action counterfactuals or propensities for richer RL evaluation.

## Quickstart Commands
```bash
cd /Users/yashrajput/Desktop/ShodhAi

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# preprocess (already done for 300k)
python scripts/preprocess.py --sample-size 300000 --out-dir artifacts/processed_300k

# supervised training
python scripts/train_supervised.py --data-dir artifacts/processed_300k --epochs 3 --batch-size 512 --pos-weight 3.0

# offline RL training
python scripts/train_offline_rl.py --data-dir artifacts/processed_300k --epochs 5 --batch-size 512

# dashboard
streamlit run app.py
```
