from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ajeppa_m4.config import LossConfig, ModelConfig
from ajeppa_m4.data import WindowArrays
from ajeppa_m4.model import initialize_online_and_target
from ajeppa_m4.training import _evaluate


def ensure_datasets(data_dir: Path):
    required_files = [data_dir / f"val_h{h}.npz" for h in [5, 10, 15, 20]]

    missing_files = [path for path in required_files if not path.exists()]

    if missing_files:
        print("Missing validation datasets:")
        for path in missing_files:
            print(f"  - {path}")

        raise FileNotFoundError(
            "Please generate the datasets first using:\n"
            "uv run python scripts/prepare_multihorizon_eval.py"
        )


def load_experiment(run_dir: Path, checkpoint_name: str):
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / checkpoint_name

    with config_path.open("r", encoding="utf-8") as f:
        saved = json.load(f)

    model_config = ModelConfig(**saved["model"])
    loss_config = LossConfig(**saved["loss"])
    seed = saved["train"]["seed"]

    key = jax.random.key(seed)
    online_template, target_template = initialize_online_and_target(model_config, key)

    online, target_encoder = eqx.tree_deserialise_leaves(
        checkpoint_path,
        (online_template, target_template),
    )

    return online, target_encoder, loss_config, saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-run", required=True)
    parser.add_argument("--state-run", required=True)
    parser.add_argument("--data-dir", default="data/multihorizon_eval")
    parser.add_argument("--output", default="multihorizon_results.csv")
    parser.add_argument("--checkpoint", default="best.eqx")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    action_run = Path(args.action_run)
    state_run = Path(args.state_run)
    data_dir = Path(args.data_dir)

    data_dir.mkdir(parents=True, exist_ok=True)
    ensure_datasets(data_dir)

    action_model, action_target, action_loss, action_saved = load_experiment(
        action_run, args.checkpoint
    )
    state_model, state_target, state_loss, state_saved = load_experiment(
        state_run, args.checkpoint
    )

    if action_model.config.use_actions is not True:
        raise ValueError("Action run must have use_actions=True.")

    if state_model.config.use_actions is not False:
        raise ValueError("State-only run must have use_actions=False.")

    if action_loss != state_loss:
        raise ValueError("The two experiments use different loss configurations.")

    action_base_config = replace(
        action_model.config,
        use_actions=False,
    )

    if action_base_config != state_model.config:
        raise ValueError("The experiments differ in architecture beyond use_actions.")

    if action_saved["train"]["seed"] != state_saved["train"]["seed"]:
        raise ValueError("The two experiments use different initialization seeds.")

    results = []

    for horizon in [5, 10, 15, 20]:
        dataset_path = data_dir / f"val_h{horizon}.npz"

        with np.load(dataset_path) as data:
            dataset = WindowArrays(
                state_window=data["state_window"],
                action_sequence=data["action_sequence"],
                action_mask=data["action_mask"],
                target_state=data["target_state"],
                horizon=data["horizon"],
            )

        dataset.validate()

        if not np.all(dataset.horizon == horizon):
            raise ValueError(f"Expected only H={horizon} in {dataset_path}")

        for model_name, online, target, loss_config in [
            ("action_conditioned", action_model, action_target, action_loss),
            ("state_only", state_model, state_target, state_loss),
        ]:
            metrics, diagnostics = _evaluate(
                online=online,
                target_encoder=target,
                dataset=dataset,
                batch_size=args.batch_size,
                loss_config=loss_config,
                seed=args.seed,
            )

            result = {
                "model": model_name,
                "horizon": horizon,
                "seconds": horizon / 50.0,
                "samples": len(dataset),
                "prediction_loss": metrics["prediction_loss"],
                "jepa_mse": diagnostics["val_latent_jepa_mse"],
                "persistence_mse": diagnostics["val_latent_persistence_mse"],
                "jepa_vs_persistence_ratio": diagnostics[
                    "val_latent_jepa_vs_persistence_ratio"
                ],
                "action_original_mse": diagnostics["action_original_mse"],
                "action_shuffled_mse": diagnostics["action_shuffled_mse"],
                "action_shuffle_ratio": diagnostics["action_shuffle_mse_ratio"],
            }

            results.append(result)

            print(
                f"{model_name:20s} | "
                f"H={horizon:2d} | "
                f"JEPA={result['jepa_mse']:.6f} | "
                f"Persistence={result['persistence_mse']:.6f} | "
                f"Ratio={result['jepa_vs_persistence_ratio']:.4f}"
            )

    import csv

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
