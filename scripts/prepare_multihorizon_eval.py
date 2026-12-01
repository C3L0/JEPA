from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.lerobot import load_lerobot_episodes, split_episode_ids
from data.normalization import NormalizationBundle
from data.windows import EpisodeAwareWindowDataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare multi-horizon temporal-shift evaluation datasets."
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("aloha_static_coffee_new")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/multihorizon_eval")
    )
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15, 20])
    parser.add_argument("--context-length", type=int, default=10)
    parser.add_argument("--min-horizon", type=int, default=5)
    parser.add_argument("--max-horizon", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shifts", nargs="+", type=int, default=[-5, -1, 0, 1, 5])
    return parser.parse_args()


def main():
    args = parse_args()

    if 0 not in args.shifts:
        raise ValueError("The shifts must include 0 (correct alignment).")

    if len(set(args.shifts)) != len(args.shifts):
        raise ValueError("Shift offsets must be unique.")

    if min(args.horizons) < args.min_horizon:
        raise ValueError("A requested horizon is below --min-horizon.")

    if max(args.horizons) > args.max_horizon:
        raise ValueError("A requested horizon exceeds --max-horizon.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading episodes...")
    episodes = load_lerobot_episodes(args.dataset_root)

    split = split_episode_ids(
        episodes,
        train_fraction=0.70,
        validation_fraction=0.15,
        seed=args.seed,
    )

    by_id = {ep.episode_id: ep for ep in episodes}
    train_episodes = [by_id[i] for i in split["train"]]
    validation_episodes = [by_id[i] for i in split["validation"]]

    print(
        f"Episodes: total={len(episodes)}, "
        f"train={len(train_episodes)}, "
        f"validation={len(validation_episodes)}"
    )

    # Match build_data_pipeline: fit exclusively on training episodes.
    normalizers = NormalizationBundle.fit(
        train_episodes,
        method="standard",
        clip=10.0,
    )

    episodes_by_id = {ep.episode_id: ep for ep in validation_episodes}

    for horizon in args.horizons:
        print(f"\nPreparing H={horizon}...")

        dataset = EpisodeAwareWindowDataset(
            episodes=validation_episodes,
            normalizers=normalizers,
            context_length=args.context_length,
            min_horizon=args.min_horizon,
            max_horizon=args.max_horizon,
            random_horizon=False,
            fixed_horizon=horizon,
            seed=args.seed + 1,
        )

        samples = []
        for index in range(len(dataset)):
            sample = dataset[index]

            episode_id = int(sample["episode_id"])
            anchor = int(sample["anchor_frame"])
            episode = episodes_by_id[episode_id]

            # Every offset must have a complete action sequence.
            valid = all(
                anchor + shift >= 0 and anchor + shift + horizon <= len(episode.actions)
                for shift in args.shifts
            )
            if valid:
                samples.append((sample, episode, episode_id, anchor))

        if not samples:
            raise RuntimeError(
                f"No valid samples remain for H={horizon}. "
                "Check the requested shifts and episode lengths."
            )

        state_windows = []
        action_sequences = []
        action_masks = []
        target_states = []
        episode_ids = []
        anchor_frames = []
        target_frames = []

        shifted_actions = {shift: [] for shift in args.shifts}

        for sample, episode, episode_id, anchor in samples:
            state_windows.append(sample["state_window"])
            action_sequences.append(sample["action_sequence"])
            action_masks.append(sample["action_mask"])
            target_states.append(sample["target_state"])

            episode_ids.append(episode_id)
            anchor_frames.append(anchor)
            target_frames.append(int(sample["target_frame"]))

            for shift in args.shifts:
                start = anchor + shift
                raw_actions = episode.actions[start : start + horizon]

                # Use the same training-fitted action normalizer.
                normalized = normalizers.action.transform(raw_actions)

                # Keep the fixed max_horizon shape used by the model.
                padded = np.zeros_like(sample["action_sequence"])
                padded[:horizon] = normalized
                shifted_actions[shift].append(padded)

        arrays = {
            "state_window": np.stack(state_windows).astype(np.float32),
            "action_sequence": np.stack(action_sequences).astype(np.float32),
            "action_mask": np.stack(action_masks),
            "target_state": np.stack(target_states).astype(np.float32),
            "horizon": np.full(len(samples), horizon, dtype=np.int32),
            "episode_id": np.asarray(episode_ids, dtype=np.int32),
            "anchor_frame": np.asarray(anchor_frames, dtype=np.int32),
            "target_frame": np.asarray(target_frames, dtype=np.int32),
        }

        for shift, sequences in shifted_actions.items():
            arrays[f"action_sequence_shift_{shift:+d}"] = np.stack(sequences).astype(
                np.float32
            )

        # The zero-shift sequence must reproduce the dataset's original
        # action sequence. Check only valid action positions.
        zero_shift = arrays["action_sequence_shift_+0"]
        mask = arrays["action_mask"].astype(bool)
        if not np.allclose(
            zero_shift[mask],
            arrays["action_sequence"][mask],
            atol=1e-5,
        ):
            raise RuntimeError(
                f"H={horizon}: zero-shift actions do not match "
                "the original dataset action sequences."
            )

        # All shifts must use precisely the same samples and ordering.
        assert len(np.unique(arrays["horizon"])) == 1
        assert np.all(arrays["horizon"] == horizon)

        output_path = args.output_dir / f"val_h{horizon}.npz"
        np.savez_compressed(output_path, **arrays)

        print(f"  Samples: {len(samples)}")
        print(f"  State windows: {arrays['state_window'].shape}")
        print(f"  Action sequences: {arrays['action_sequence'].shape}")
        print(f"  Episode IDs: {len(np.unique(arrays['episode_id']))}")
        print(f"  Shifts: {args.shifts}")
        print(f"  Saved: {output_path}")

    print("\nTemporal-shift datasets prepared successfully.")


if __name__ == "__main__":
    main()
