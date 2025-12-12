"""
Train a simple offline RL policy (CQL) on the LendingClub dataset.

We treat every historical loan as having action=1 (approved) with reward computed in preprocessing.
For evaluation we report the conservative Q estimate from CQL as a proxy for policy value.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from d3rlpy.datasets import MDPDataset
from d3rlpy.algos import DiscreteCQLConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/processed_sample"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--out-model", type=Path, default=Path("artifacts/cql_policy.d3"))
    args = parser.parse_args()

    X_train = np.load(args.data_dir / "X_train.npy")
    X_test = np.load(args.data_dir / "X_test.npy")
    r_train = np.load(args.data_dir / "r_train.npy")
    r_test = np.load(args.data_dir / "r_test.npy")

    # All historical actions are approves (1); terminals are zero since single-step
    a_train = np.ones((len(X_train), 1), dtype=np.int64)
    a_test = np.ones((len(X_test), 1), dtype=np.int64)
    terminals_train = np.ones((len(X_train), 1), dtype=np.bool_)
    terminals_test = np.ones((len(X_test), 1), dtype=np.bool_)

    train_dataset = MDPDataset(
        observations=X_train, actions=a_train, rewards=r_train, terminals=terminals_train
    )
    test_dataset = MDPDataset(
        observations=X_test, actions=a_test, rewards=r_test, terminals=terminals_test
    )

    config = DiscreteCQLConfig(batch_size=args.batch_size)
    algo = config.create(device="cpu")
    n_samples = train_dataset.size()
    steps = max(args.epochs * n_samples // args.batch_size, 1)
    algo.fit(
        train_dataset,
        n_steps=steps,
        n_steps_per_epoch=max(train_dataset.transition_count // args.batch_size, 1),
    )

    # Conservative estimate of value on test dataset
    q_values = algo.predict_value(X_test, a_test)
    estimated_value = float(np.mean(q_values))
    print("Estimated policy value (mean Q over test approvals):", round(estimated_value, 3))
    algo.save_model(str(args.out_model))
    print("Saved CQL policy to", args.out_model)


if __name__ == "__main__":
    main()

