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


# WindowArrays is imported by training.py in the existing project.
WindowArrays = training.WindowArrays
_evaluate = training._evaluate


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate A-JEPA under temporally shifted action sequences."
    )
    parser.add_argument("--action-run", type=Path, required=True)
    parser.add_argument("--state-run", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/multihorizon_eval"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/temporal_shift_eval/results.csv")
    )
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15, 20])
    parser.add_argument("--shifts", nargs="+", type=int, default=[-5, -1, 0, 1, 5])
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def load_checkpoint(run_dir: Path):
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "best.eqx"

    if not config_path.exists():
        raise FileNotFoundError(f"Missing config: {config_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    with config_path.open() as f:
        saved = json.load(f)

    model_config = ModelConfig(**saved["model"])
    loss_config = LossConfig(**saved["loss"])
    seed = int(saved["train"]["seed"])

    key = jax.random.key(seed)
    online_template, target_template = initialize_online_and_target(model_config, key)

    online, target_encoder = eqx.tree_deserialise_leaves(
        checkpoint_path,
        (online_template, target_template),
    )

    return online, target_encoder, model_config, loss_config, seed


def load_shifted_dataset(path: Path, horizon: int, shift: int):
    with np.load(path, allow_pickle=False) as data:
        required = [
            "state_window",
            "action_mask",
            "target_state",
            "horizon",
            f"action_sequence_shift_{shift:+d}",
        ]

        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(
                f"{path} is missing {missing}. Run prepare_multihorizon_eval.py again."
            )

        state_window = data["state_window"].copy()
        action_mask = data["action_mask"].copy()
        target_state = data["target_state"].copy()
        horizons = data["horizon"].copy()
        action_sequence = data[f"action_sequence_shift_{shift:+d}"].copy()

        if "episode_id" not in data or "anchor_frame" not in data:
            raise KeyError(
                f"{path} has no episode/anchor metadata. "
                "Run prepare_multihorizon_eval.py again."
            )

        episode_ids = data["episode_id"].copy()
        anchor_frames = data["anchor_frame"].copy()

    if not np.all(horizons == horizon):
        raise ValueError(f"{path}: expected every sample to have H={horizon}.")

    if not (
        len(state_window)
        == len(action_sequence)
        == len(action_mask)
        == len(target_state)
        == len(episode_ids)
        == len(anchor_frames)
    ):
        raise ValueError(f"{path}: inconsistent sample counts.")

    # WindowArrays.from_npz() is the existing project's data interface.
    # Construct a new instance with the shifted action sequence.
    dataset = WindowArrays(
        state_window=state_window,
        action_sequence=action_sequence,
        action_mask=action_mask,
        target_state=target_state,
        horizon=horizons,
    )

    return dataset, len(state_window)


def get_metric(metrics, diagnostics, candidates):
    for key in candidates:
        if key in diagnostics:
            return float(diagnostics[key])
        if key in metrics:
            return float(metrics[key])

    raise KeyError(
        f"Could not find any of these metric keys: {candidates}. "
        f"Available metric keys: {list(metrics)}; "
        f"diagnostic keys: {list(diagnostics)}"
    )


def evaluate_one(
    online,
    target_encoder,
    dataset,
    loss_config,
    seed,
    batch_size,
):
    metrics, diagnostics = _evaluate(
        online=online,
        target_encoder=target_encoder,
        dataset=dataset,
        batch_size=batch_size,
        loss_config=loss_config,
        seed=seed,
    )

    jepa_mse = get_metric(
        metrics,
        diagnostics,
        ["action_original_mse", "val_latent_jepa_mse"],
    )

    persistence_mse = get_metric(
        metrics,
        diagnostics,
        ["val_latent_persistence_mse", "persistence_mse"],
    )

    prediction_loss = float(metrics["prediction_loss"])

    ratio = jepa_mse / persistence_mse if persistence_mse > 0 else float("inf")

    return {
        "prediction_loss": prediction_loss,
        "jepa_mse": jepa_mse,
        "persistence_mse": persistence_mse,
        "jepa_vs_persistence_ratio": ratio,
    }


def main():
    args = parse_args()

    if 0 not in args.shifts:
        raise ValueError("Shifts must include 0 (correct alignment).")

    if args.batch_size < 2:
        raise ValueError("batch size must be at least 2.")

    print("Loading action-conditioned checkpoint...")
    action_online, action_target, action_config, action_loss, action_seed = (
        load_checkpoint(args.action_run)
    )

    print("Loading state-only checkpoint...")
    state_online, state_target, state_config, state_loss, state_seed = load_checkpoint(
        args.state_run
    )

    if not action_config.use_actions:
        raise ValueError("The action-run checkpoint has use_actions=False.")

    if state_config.use_actions:
        raise ValueError("The state-run checkpoint has use_actions=True.")

    if action_seed != state_seed:
        raise ValueError(f"Checkpoint seeds differ: {action_seed} vs {state_seed}.")

    # Apart from use_actions, architecture settings must match.
    action_config_dict = action_config.__dict__.copy()
    state_config_dict = state_config.__dict__.copy()
    action_config_dict.pop("use_actions")
    state_config_dict.pop("use_actions")

    if action_config_dict != state_config_dict:
        raise ValueError(
            "The two checkpoints have different architecture settings "
            "beyond use_actions."
        )

    if action_loss != state_loss:
        raise ValueError("The two checkpoints have different loss configs.")

    models = {
        "action_conditioned": (action_online, action_target, action_loss),
        "state_only": (state_online, state_target, state_loss),
    }

    rows = []

    for horizon in args.horizons:
        path = args.data_dir / f"val_h{horizon}.npz"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run prepare_multihorizon_eval.py first."
            )

        print(f"\n{'=' * 65}")
        print(f"Horizon H={horizon} ({horizon / 50.0:.2f} seconds)")
        print(f"{'=' * 65}")

        # Cache datasets so each shift uses identical sample ordering.
        datasets = {}
        sample_count = None

        for shift in args.shifts:
            dataset, count = load_shifted_dataset(path, horizon, shift)
            datasets[shift] = dataset

            if sample_count is None:
                sample_count = count
            elif count != sample_count:
                raise RuntimeError("Sample count differs across temporal shifts.")

        for model_name, (online, target, loss_config) in models.items():
            print(f"\n{model_name}")

            model_results = {}

            for shift in args.shifts:
                dataset = datasets[shift]

                result = evaluate_one(
                    online=online,
                    target_encoder=target,
                    dataset=dataset,
                    loss_config=loss_config,
                    seed=action_seed,
                    batch_size=args.batch_size,
                )

                model_results[shift] = result

                print(
                    f"  shift={shift:+3d} frames "
                    f"({shift / 50.0:+.2f}s) | "
                    f"JEPA MSE={result['jepa_mse']:.6f} | "
                    f"Persistence={result['persistence_mse']:.6f}"
                )

            correct_mse = model_results[0]["jepa_mse"]
            persistence_mse = model_results[0]["persistence_mse"]

            for shift in args.shifts:
                result = model_results[shift]

                rows.append(
                    {
                        "model": model_name,
                        "horizon": horizon,
                        "horizon_seconds": horizon / 50.0,
                        "shift_frames": shift,
                        "shift_seconds": shift / 50.0,
                        "samples": sample_count,
                        "prediction_loss": result["prediction_loss"],
                        "jepa_mse": result["jepa_mse"],
                        "persistence_mse": result["persistence_mse"],
                        "jepa_vs_persistence_ratio": (
                            result["jepa_vs_persistence_ratio"]
                        ),
                        "mse_vs_correct_ratio": (
                            result["jepa_mse"] / correct_mse
                            if correct_mse > 0
                            else float("inf")
                        ),
                    }
                )

            print("\n  Relative error compared with correct alignment:")
            for shift in args.shifts:
                ratio = (
                    model_results[shift]["jepa_mse"] / correct_mse
                    if correct_mse > 0
                    else float("inf")
                )
                print(f"    shift {shift:+3d}: {ratio:.4f}x")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {args.output}")
    print("Checkpoints were only read; no model files were modified.")


if __name__ == "__main__":
    main()
