from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ajeppa_m4.config import ModelConfig, LossConfig
from ajeppa_m4.model import initialize_online_and_target
import ajeppa_m4.training as training


WindowArrays = training.WindowArrays
_evaluate = training._evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate A-JEPA action ablations.")
    parser.add_argument("--action-run", type=Path, required=True)
    parser.add_argument("--state-run", type=Path, required=True)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/multihorizon_eval"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/action_ablation_eval/results.csv"),
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[5, 10, 15, 20],
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def load_checkpoint(run_dir: Path):
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "best.eqx"

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    with config_path.open() as f:
        saved = json.load(f)

    model_config = ModelConfig(**saved["model"])
    loss_config = LossConfig(**saved["loss"])
    model_seed = int(saved["train"]["seed"])

    key = jax.random.key(model_seed)
    online_template, target_template = initialize_online_and_target(model_config, key)

    online, target_encoder = eqx.tree_deserialise_leaves(
        checkpoint_path,
        (online_template, target_template),
    )

    return online, target_encoder, model_config, loss_config, model_seed


def load_dataset(path: Path, expected_horizon: int):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run prepare_multihorizon_eval.py first."
        )

    with np.load(path, allow_pickle=False) as data:
        required = [
            "state_window",
            "action_sequence",
            "action_mask",
            "target_state",
            "horizon",
        ]
        missing = [key for key in required if key not in data]

        if missing:
            raise KeyError(f"{path} is missing fields: {missing}")

        arrays = {key: data[key].copy() for key in required}

        # Metadata is useful for auditing, although not needed by the model.
        episode_ids = data["episode_id"].copy() if "episode_id" in data else None
        anchor_frames = data["anchor_frame"].copy() if "anchor_frame" in data else None

    if not np.all(arrays["horizon"] == expected_horizon):
        raise ValueError(f"{path}: expected all horizons to equal {expected_horizon}.")

    n = len(arrays["state_window"])
    if any(len(value) != n for value in arrays.values()):
        raise ValueError(f"{path}: inconsistent array lengths.")

    if arrays["action_sequence"].shape[:2] != arrays["action_mask"].shape:
        raise ValueError(f"{path}: action_sequence and action_mask shapes disagree.")

    if not np.all(arrays["action_mask"].sum(axis=1) == expected_horizon):
        raise ValueError(
            f"{path}: action masks do not contain exactly H valid actions."
        )

    return arrays, episode_ids, anchor_frames


def make_dataset(arrays, action_sequence):
    return WindowArrays(
        state_window=arrays["state_window"],
        action_sequence=action_sequence.astype(np.float32),
        action_mask=arrays["action_mask"],
        target_state=arrays["target_state"],
        horizon=arrays["horizon"],
    )


def make_ablation_sequences(arrays, horizon, seed):
    original = arrays["action_sequence"].copy()
    mask = arrays["action_mask"].astype(bool)
    n, max_horizon, action_dim = original.shape

    if not np.all(mask[:, :horizon]):
        raise ValueError("Expected a valid prefix action mask.")

    if np.any(mask[:, horizon:]):
        raise ValueError("Unexpected valid actions after the horizon.")

    # Original correctly aligned sequence.
    conditions = {
        "original": original.copy(),
    }

    # Zero in standard-normalized action space corresponds to the
    # training-set mean before clipping.
    zero_actions = original.copy()
    zero_actions[mask] = 0.0
    conditions["zero_normalized"] = zero_actions

    # Same intervention as zero_normalized under standard normalization.
    # Kept as a separate label to make the equivalence explicit.
    conditions["training_mean_normalized"] = zero_actions.copy()

    # Shuffle complete action sequences between samples.
    # All samples in this file have the same horizon.
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)

    # Avoid an identity permutation when N > 1.
    if n > 1 and np.array_equal(permutation, np.arange(n)):
        permutation = np.roll(permutation, 1)

    shuffled = original[permutation].copy()
    conditions["shuffled"] = shuffled

    # Reverse only the valid prefix; leave padding untouched.
    reversed_actions = original.copy()
    reversed_actions[:, :horizon, :] = original[:, :horizon, :][:, ::-1, :]
    conditions["reversed"] = reversed_actions

    # Ensure all conditions retain the original fixed tensor shape.
    for name, sequence in conditions.items():
        if sequence.shape != (n, max_horizon, action_dim):
            raise RuntimeError(
                f"{name}: unexpected action sequence shape {sequence.shape}."
            )

        if not np.all(sequence[~mask] == 0.0):
            raise RuntimeError(f"{name}: padded action positions were modified.")

    return conditions


def find_metric(metrics, diagnostics, keys):
    for key in keys:
        if key in metrics:
            return float(metrics[key])
        if key in diagnostics:
            return float(diagnostics[key])

    raise KeyError(
        f"Could not find metric among {keys}. "
        f"Metrics: {list(metrics.keys())}; "
        f"diagnostics: {list(diagnostics.keys())}"
    )


def evaluate_condition(
    online,
    target_encoder,
    dataset,
    loss_config,
    model_seed,
    batch_size,
):
    metrics, diagnostics = _evaluate(
        online=online,
        target_encoder=target_encoder,
        dataset=dataset,
        batch_size=batch_size,
        loss_config=loss_config,
        seed=model_seed,
    )

    jepa_mse = find_metric(
        metrics,
        diagnostics,
        ["action_original_mse", "val_latent_jepa_mse"],
    )

    persistence_mse = find_metric(
        metrics,
        diagnostics,
        ["val_latent_persistence_mse", "persistence_mse"],
    )

    prediction_loss = float(metrics["prediction_loss"])

    return {
        "prediction_loss": prediction_loss,
        "jepa_mse": jepa_mse,
        "persistence_mse": persistence_mse,
        "jepa_vs_persistence_ratio": (
            jepa_mse / persistence_mse if persistence_mse > 0 else float("inf")
        ),
    }


def main():
    args = parse_args()

    if args.batch_size < 2:
        raise ValueError("--batch-size must be at least 2.")

    print("Loading action-conditioned checkpoint...")
    (
        action_online,
        action_target,
        action_config,
        action_loss,
        action_seed,
    ) = load_checkpoint(args.action_run)

    print("Loading state-only checkpoint...")
    (
        state_online,
        state_target,
        state_config,
        state_loss,
        state_seed,
    ) = load_checkpoint(args.state_run)

    if not action_config.use_actions:
        raise ValueError("Action-conditioned run has use_actions=False.")

    if state_config.use_actions:
        raise ValueError("State-only run has use_actions=True.")

    if action_seed != state_seed:
        raise ValueError("The checkpoint training seeds differ.")

    action_config_dict = action_config.__dict__.copy()
    state_config_dict = state_config.__dict__.copy()
    action_config_dict.pop("use_actions")
    state_config_dict.pop("use_actions")

    if action_config_dict != state_config_dict:
        raise ValueError("Model configurations differ beyond use_actions.")

    if action_loss != state_loss:
        raise ValueError("Loss configurations differ.")

    models = {
        "action_conditioned": (
            action_online,
            action_target,
            action_loss,
            action_seed,
        ),
        "state_only": (
            state_online,
            state_target,
            state_loss,
            state_seed,
        ),
    }

    rows = []

    for horizon in args.horizons:
        path = args.data_dir / f"val_h{horizon}.npz"
        arrays, episode_ids, anchor_frames = load_dataset(path, horizon)

        sample_count = len(arrays["state_window"])

        print(f"\n{'=' * 65}")
        print(f"H={horizon} ({horizon / 50.0:.2f}s), samples={sample_count}")
        print(f"{'=' * 65}")

        conditions = make_ablation_sequences(
            arrays,
            horizon=horizon,
            seed=args.seed + horizon,
        )

        for model_name, (
            online,
            target_encoder,
            loss_config,
            model_seed,
        ) in models.items():
            print(f"\n{model_name}")

            condition_results = {}

            for condition_name, action_sequence in conditions.items():
                dataset = make_dataset(arrays, action_sequence)

                result = evaluate_condition(
                    online=online,
                    target_encoder=target_encoder,
                    dataset=dataset,
                    loss_config=loss_config,
                    model_seed=model_seed,
                    batch_size=args.batch_size,
                )

                condition_results[condition_name] = result

                print(
                    f"  {condition_name:25s} | "
                    f"JEPA={result['jepa_mse']:.6f} | "
                    f"Persistence={result['persistence_mse']:.6f} | "
                    f"Ratio={result['jepa_vs_persistence_ratio']:.3f}"
                )

            original_mse = condition_results["original"]["jepa_mse"]

            for condition_name, result in condition_results.items():
                rows.append(
                    {
                        "model": model_name,
                        "horizon": horizon,
                        "seconds": horizon / 50.0,
                        "condition": condition_name,
                        "samples": sample_count,
                        "prediction_loss": result["prediction_loss"],
                        "jepa_mse": result["jepa_mse"],
                        "persistence_mse": result["persistence_mse"],
                        "jepa_vs_persistence_ratio": (
                            result["jepa_vs_persistence_ratio"]
                        ),
                        "mse_vs_original_ratio": (
                            result["jepa_mse"] / original_mse
                            if original_mse > 0
                            else float("inf")
                        ),
                    }
                )

            print("\n  Relative error vs original:")
            for condition_name, result in condition_results.items():
                ratio = (
                    result["jepa_mse"] / original_mse
                    if original_mse > 0
                    else float("inf")
                )
                print(f"    {condition_name:25s}: {ratio:.4f}x")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise RuntimeError("No evaluation results were generated.")

    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {args.output}")
    print("Existing checkpoints were only read, not modified.")


if __name__ == "__main__":
    main()
