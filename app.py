"""
Interactive dashboard for LendingClub policy optimization.

Run:
    streamlit run app.py

Prereqs:
    - artifacts/processed_300k/ with preprocess.joblib and features.txt
    - artifacts/supervised_mlp.pt
    - artifacts/cql_policy.d3
"""

from __future__ import annotations

import pathlib
from functools import lru_cache
from typing import Dict, Any

import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn
from d3rlpy.algos import DiscreteCQLConfig
import joblib


ARTIFACT_DIR = pathlib.Path("artifacts/processed_300k")
MODEL_PATH = pathlib.Path("artifacts/supervised_mlp.pt")
RL_PATH = pathlib.Path("artifacts/cql_policy.d3")
DEFAULT_THRESHOLD = 0.4561  # best F1 from training run


NUMERIC_DEFAULTS: Dict[str, float] = {
    "loan_amnt": 15000.0,
    "int_rate": 12.5,
    "installment": 450.0,
    "annual_inc": 80000.0,
    "dti": 18.0,
    "delinq_2yrs": 0.0,
    "inq_last_6mths": 1.0,
    "open_acc": 10.0,
    "pub_rec": 0.0,
    "revol_bal": 12000.0,
    "revol_util": 55.0,
    "total_acc": 25.0,
    "mort_acc": 1.0,
    "pub_rec_bankruptcies": 0.0,
}

CATEGORICAL_DEFAULTS: Dict[str, Any] = {
    "term": " 36 months",
    "grade": "C",
    "sub_grade": "C3",
    "emp_length": "10+ years",
    "home_ownership": "MORTGAGE",
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "addr_state": "CA",
    "application_type": "Individual",
}


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@lru_cache()
def load_preprocess():
    pipeline = joblib.load(ARTIFACT_DIR / "preprocess.joblib")
    feature_names = (ARTIFACT_DIR / "features.txt").read_text().splitlines()
    return pipeline, feature_names


@lru_cache()
def load_supervised_model(in_dim: int) -> nn.Module:
    model = MLP(in_dim)
    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


@lru_cache()
def load_cql_model():
    # The saved policy is a binary .d3; rebuild config and load weights.
    _, feature_names = load_preprocess()
    obs_shape = (len(feature_names),)
    cfg = DiscreteCQLConfig()
    algo = cfg.create(device="cpu")
    # Manually set signatures to match training
    algo.create_impl(
        observation_shape=obs_shape,
        action_size=2,
    )
    algo.load_model(str(RL_PATH))
    return algo


def build_input_df(user_inputs: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([user_inputs])


def main():
    st.set_page_config(page_title="LendingClub Policy Dashboard", layout="wide")
    st.markdown(
        """
        <style>
        .hero {
            background: linear-gradient(135deg, #0f172a, #1e293b 60%, #0ea5e9);
            color: #e2e8f0;
            padding: 18px 24px;
            border-radius: 16px;
            margin-bottom: 16px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        }
        .metric-card {
            padding: 14px 16px;
            border-radius: 14px;
            border: 1px solid #e2e8f0;
            background: rgba(255,255,255,0.92);
            backdrop-filter: blur(6px);
            box-shadow: 0 8px 18px rgba(15,23,42,0.08);
        }
        .pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            color: #0f172a;
            background: #e2e8f0;
            margin-right: 6px;
        }
        .pill.green { background: #dcfce7; color: #14532d;}
        .pill.red { background: #fee2e2; color: #991b1b;}
        .pill.blue { background: #dbeafe; color: #1d4ed8;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <h2 style="margin-bottom:6px;">LendingClub Policy Optimization</h2>
            <p style="margin:0;">Live side-by-side view of supervised risk scoring vs. offline RL value. Adjust threshold, inspect Q-values, and compare actions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline, feature_names = load_preprocess()

    st.sidebar.header("Loan Application Inputs")
    inputs: Dict[str, Any] = {}
    # numeric inputs
    for name, default in NUMERIC_DEFAULTS.items():
        inputs[name] = st.sidebar.number_input(name, value=float(default))
    # categorical inputs
    for name, default in CATEGORICAL_DEFAULTS.items():
        inputs[name] = st.sidebar.text_input(name, value=str(default))

    df_input = build_input_df(inputs)
    X = pipeline.transform(df_input)
    X = np.asarray(X, dtype=np.float32)

    # Threshold control
    thresh = st.sidebar.slider(
        "Decision threshold (default prob < threshold => Approve)",
        min_value=0.05,
        max_value=0.9,
        value=float(DEFAULT_THRESHOLD),
        step=0.01,
    )

    # Supervised prediction
    clf = load_supervised_model(X.shape[1])
    with torch.no_grad():
        prob = torch.sigmoid(clf(torch.from_numpy(X))).item()
    decision = "Approve" if prob < thresh else "Deny"

    # RL value estimates
    rl = load_cql_model()
    q_approve = float(rl.predict_value(X, np.array([[1]], dtype=np.int64)))
    q_deny = float(rl.predict_value(X, np.array([[0]], dtype=np.int64)))
    rl_action = "Approve" if q_approve >= q_deny else "Deny"

    tabs = st.tabs(["Overview", "Inputs & Details", "Notes"])

    with tabs[0]:
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Default Probability (MLP)", f"{prob:.3f}")
            st.metric("Threshold", f"{thresh:.3f}")
            st.metric("MLP Decision", decision)
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("CQL Q(Approve)", f"{q_approve:.2f}")
            st.metric("CQL Q(Deny)", f"{q_deny:.2f}")
            st.metric("CQL Policy Action", rl_action)
            st.markdown("</div>", unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            aligned = decision == rl_action
            pill_class = "pill green" if aligned else "pill red"
            pill_text = "Aligned ✅" if aligned else "Mismatch ⚠️"
            st.markdown(f'<span class="{pill_class}">{pill_text}</span>', unsafe_allow_html=True)
            st.write("If mismatch, RL weighs profit vs. loss; MLP weighs default risk.")
            gap = q_approve - q_deny
            st.metric("Q Gap (Approve - Deny)", f"{gap:.2f}")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("#### Q-Value Comparison")
        q_df = pd.DataFrame({"Action": ["Approve", "Deny"], "Q Value": [q_approve, q_deny]})
        st.bar_chart(q_df.set_index("Action"))

    with tabs[1]:
        st.markdown("#### Current Inputs")
        st.dataframe(df_input)
        st.markdown("#### How decisions are computed")
        st.write(
            "- **MLP**: predicts default probability; approve if prob < threshold (slide in sidebar). "
            "Threshold tuned for best F1 in training."
        )
        st.write(
            "- **CQL**: estimates expected return for each action; picks the higher-Q action. "
            "Trained on approve-only logs; Q(Deny) is extrapolated."
        )
        st.markdown("#### Quick Style Legend")
        st.markdown(
            '<span class="pill blue">Risk</span><span class="pill green">Aligned</span><span class="pill red">Mismatch</span>',
            unsafe_allow_html=True,
        )

    with tabs[2]:
        st.write(
            "- Adjust the threshold to match your risk appetite; higher threshold approves more but risks defaults."
        )
        st.write(
            "- Q-values are conservative; add deny/propensity data for stronger offline RL evaluation."
        )
        st.write(
            "- For interview: highlight the profit-aware RL vs. risk-aware classifier trade-off, and how the slider demonstrates business alignment."
        )


if __name__ == "__main__":
    main()

