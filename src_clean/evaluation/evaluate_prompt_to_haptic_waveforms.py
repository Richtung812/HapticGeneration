"""Offline Prompt -> semantic -> generator -> waveform diagnostic.

This is the first end-to-end inference check for the new natural-language
front end.  It deliberately keeps residual diffusion, the critic and PPO out
of the path so that failures can be attributed to the language/generator
connection itself.  All pretrained modules remain frozen and no dataset split
or ground-truth vibration is read.

The decoded six-channel tensors are model-space signals, not hardware-ready
commands.  Real Touch controls and piezo safety conversion are connected in a
later stage.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src_clean.models.codec_base import (
    ACTION_TO_ID,
    ACTION_VALID_CHANNELS,
    ACTION_VALID_LENGTH,
)
from src_clean.models.prompt_semantic_adapter import (
    GENERATOR_SEMANTIC_NAMES,
    PROMPT_ATTRIBUTE_NAMES,
    MaskAwarePromptSemanticAdapter,
    PromptSemanticAdapterConfig,
)
from src_clean.training.train_prompt_semantic_adapter import (
    encode_prompts,
    load_reasoner,
    safe_load,
)
from src_clean.utils.model_io import (
    denormalize,
    load_codec,
    load_generator,
    load_latent_stats,
)


DEFAULT_PROMPTS = [
    "A hard and smooth surface.",
    "A soft and highly deformable surface.",
    "A rough surface with coarse grain.",
    "A slippery surface with fine texture.",
    "A firm surface with strong rebound.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen offline Prompt-to-haptic waveform diagnostic."
    )
    parser.add_argument("--language-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path, required=True)
    parser.add_argument("--latent-normalization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="Optional UTF-8 .txt (one prompt per line) or JSON string list.",
    )
    parser.add_argument(
        "--actions",
        nargs="+",
        choices=list(ACTION_TO_ID),
        default=list(ACTION_TO_ID),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}:\n  {path}")


def read_prompts(path: Path | None) -> list[str]:
    if path is None:
        values = list(DEFAULT_PROMPTS)
    else:
        require_file(path, "prompt file")
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".json":
            loaded = json.loads(text)
            if not isinstance(loaded, list):
                raise ValueError("Prompt JSON must contain a string list.")
            values = [str(item).strip() for item in loaded]
        else:
            values = [line.strip() for line in text.splitlines()]
    values = [value for value in values if value]
    if len(values) < 2:
        raise ValueError("At least two non-empty prompts are required.")
    if len(set(values)) != len(values):
        raise ValueError("Prompt list contains duplicates.")
    return values


def prepare_output(path: Path, overwrite: bool) -> Path:
    path = path.resolve()
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output exists: {path}\nRe-run with --overwrite to replace it."
            )
        shutil.rmtree(path)
    (path / "signals").mkdir(parents=True)
    return path


def load_adapter(path: Path, device: torch.device):
    checkpoint = safe_load(path, device)
    required = {
        "model_state_dict",
        "model_config",
        "prompt_attribute_names",
        "generator_semantic_names",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise KeyError(f"Adapter checkpoint missing keys: {missing}")
    if list(checkpoint["prompt_attribute_names"]) != PROMPT_ATTRIBUTE_NAMES:
        raise ValueError("Adapter prompt-attribute order is incompatible.")
    if list(checkpoint["generator_semantic_names"]) != GENERATOR_SEMANTIC_NAMES:
        raise ValueError("Adapter generator-semantic order is incompatible.")
    model = MaskAwarePromptSemanticAdapter(
        PromptSemanticAdapterConfig.from_dict(checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


def build_masks(actions: list[str], device: torch.device):
    time_mask = torch.zeros(
        len(actions), 5000, device=device, dtype=torch.float32
    )
    channel_mask = torch.zeros(
        len(actions), 6, device=device, dtype=torch.float32
    )
    for index, action in enumerate(actions):
        time_mask[index, : ACTION_VALID_LENGTH[action]] = 1.0
        channel_mask[index, ACTION_VALID_CHANNELS[action]] = 1.0
    return time_mask, channel_mask


@torch.no_grad()
def decode_signals(
    generator,
    codec,
    latent_stats: dict[str, np.ndarray],
    semantics: torch.Tensor,
    actions: list[str],
    device: torch.device,
):
    action_id = torch.tensor(
        [ACTION_TO_ID[action] for action in actions],
        device=device,
        dtype=torch.long,
    )
    control_dim = int(generator.config.control_dim)
    # This diagnostic isolates language conditioning.  A zero control mask
    # means that no runtime Touch measurement has been supplied yet.
    control = torch.zeros(
        len(actions), control_dim, device=device, dtype=torch.float32
    )
    control_mask = torch.zeros_like(control)
    time_mask, channel_mask = build_masks(actions, device)
    prediction = generator(semantics, action_id, control, control_mask)
    factors = {
        "z_material": denormalize(
            prediction["z_material"],
            action_id,
            latent_stats["z_material_mean"],
            latent_stats["z_material_std"],
        ),
        "z_low": denormalize(
            prediction["z_low"],
            action_id,
            latent_stats["z_low_mean"],
            latent_stats["z_low_std"],
        ),
        "z_high": denormalize(
            prediction["z_high"],
            action_id,
            latent_stats["z_high_mean"],
            latent_stats["z_high_std"],
        ),
    }
    signal = torch.zeros(
        len(actions), 6, 5000, device=device, dtype=torch.float32
    )
    for action in ACTION_TO_ID:
        selected = action_id == ACTION_TO_ID[action]
        if not bool(selected.any()):
            continue
        signal[selected] = codec.decode_action(
            action,
            {name: value[selected] for name, value in factors.items()},
            time_mask[selected],
            channel_mask[selected],
        )
    return {
        "signal": signal,
        "action_id": action_id,
        "control": control,
        "control_mask": control_mask,
        "time_mask": time_mask,
        "channel_mask": channel_mask,
        **factors,
    }


def mean_pairwise_distance(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    distances = []
    for first in range(len(values)):
        for second in range(first + 1, len(values)):
            distances.append(float(np.mean(np.abs(values[first] - values[second]))))
    return float(np.mean(distances))


def save_preview(
    output: Path,
    prompts: list[str],
    actions: list[str],
    signals: np.ndarray,
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except Exception as error:  # Plotting is useful but not required for audit.
        print(f"Waveform preview skipped: {error}")
        return None
    unique_actions = [action for action in ACTION_TO_ID if action in actions]
    figure, axes = plt.subplots(
        len(unique_actions), 1, figsize=(12, 3.2 * len(unique_actions)), squeeze=False
    )
    colors = ["#32599E", "#00A9ED", "#6AA642", "#B255CE", "#EF7729"]
    for axis, action in zip(axes[:, 0], unique_actions):
        action_rows = [index for index, value in enumerate(actions) if value == action]
        length = ACTION_VALID_LENGTH[action]
        channels = ACTION_VALID_CHANNELS[action]
        for local_index, row_index in enumerate(action_rows):
            value = signals[row_index, channels, :length]
            envelope = np.sqrt(np.mean(np.square(value), axis=0) + 1e-10)
            sample_index = int(row_index // len(unique_actions))
            axis.plot(
                np.linspace(0.0, 1.0, len(envelope)),
                envelope,
                linewidth=1.0,
                color=colors[local_index % len(colors)],
                label=f"P{sample_index + 1}",
                alpha=0.9,
            )
        axis.set_title(f"{action.capitalize()} - valid-channel RMS envelope")
        axis.set_xlabel("Normalized time")
        axis.set_ylabel("Model-space amplitude")
        axis.grid(alpha=0.18)
        axis.legend(ncol=min(5, len(prompts)), frameon=False)
    figure.tight_layout()
    path = output / "prompt_to_haptic_waveform_preview.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path.name


def evaluate(args: argparse.Namespace) -> None:
    for path, label in (
        (args.language_checkpoint, "language checkpoint"),
        (args.adapter_checkpoint, "semantic-adapter checkpoint"),
        (args.generator_checkpoint, "generator checkpoint"),
        (args.codec_checkpoint, "codec checkpoint"),
        (args.latent_normalization, "latent normalization"),
    ):
        require_file(path, label)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = prepare_output(args.output, args.overwrite)
    prompts = read_prompts(args.prompt_file)

    tokenizer, reasoner, language_checkpoint, encoder_source = load_reasoner(
        args.language_checkpoint, device
    )
    adapter, adapter_checkpoint = load_adapter(args.adapter_checkpoint, device)
    generator = load_generator(args.generator_checkpoint, device)
    codec = load_codec(args.codec_checkpoint, device)
    latent_stats = load_latent_stats(args.latent_normalization)

    prompt_frame = pd.DataFrame({"prompt_en": prompts})
    max_length = int(language_checkpoint["model_config"].get("max_length", 64))
    level_probability, mask_probability = encode_prompts(
        prompt_frame,
        tokenizer,
        reasoner,
        device,
        args.batch_size,
        max_length,
    )
    level_probability = level_probability.to(device)
    mask_probability = mask_probability.to(device)
    with torch.no_grad():
        adapted = adapter(level_probability, mask_probability)
    generator_semantic = adapted["generator_semantic"]

    expanded_semantics = []
    expanded_actions = []
    expanded_prompt_indices = []
    for prompt_index in range(len(prompts)):
        for action in args.actions:
            expanded_semantics.append(generator_semantic[prompt_index])
            expanded_actions.append(action)
            expanded_prompt_indices.append(prompt_index)
    expanded_semantics_tensor = torch.stack(expanded_semantics)
    decoded = decode_signals(
        generator,
        codec,
        latent_stats,
        expanded_semantics_tensor,
        expanded_actions,
        device,
    )
    signal = decoded["signal"].detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(signal).all():
        raise RuntimeError("Decoded signal contains NaN or infinity.")

    level_np = level_probability.detach().cpu().numpy()
    mask_np = mask_probability.detach().cpu().numpy()
    prompt_value_np = adapted["prompt_semantic"].detach().cpu().numpy()
    confidence_np = adapted["ordinal_confidence"].detach().cpu().numpy()
    generator_semantic_np = generator_semantic.detach().cpu().numpy()

    semantic_rows = []
    for prompt_index, prompt in enumerate(prompts):
        row = {"prompt_index": prompt_index + 1, "prompt_en": prompt}
        for axis, name in enumerate(PROMPT_ATTRIBUTE_NAMES):
            row[f"{name}_mask_probability"] = float(mask_np[prompt_index, axis])
            row[f"{name}_ordinal_value"] = float(prompt_value_np[prompt_index, axis])
            row[f"{name}_confidence"] = float(confidence_np[prompt_index, axis])
            row[f"{name}_level_probability_json"] = json.dumps(
                level_np[prompt_index, axis].tolist()
            )
        for axis, name in enumerate(GENERATOR_SEMANTIC_NAMES):
            row[name] = float(generator_semantic_np[prompt_index, axis])
        semantic_rows.append(row)
    pd.DataFrame(semantic_rows).to_csv(
        output / "prompt_semantic_predictions.csv", index=False, encoding="utf-8-sig"
    )

    waveform_rows = []
    for row_index, (prompt_index, action) in enumerate(
        zip(expanded_prompt_indices, expanded_actions)
    ):
        length = ACTION_VALID_LENGTH[action]
        channels = ACTION_VALID_CHANNELS[action]
        valid = signal[row_index, channels, :length]
        signal_name = f"P{prompt_index + 1:02d}_{action}.npz"
        np.savez_compressed(
            output / "signals" / signal_name,
            signal=signal[row_index],
            valid_length=np.asarray(length, dtype=np.int64),
            channel_mask=decoded["channel_mask"][row_index].detach().cpu().numpy(),
            time_mask=decoded["time_mask"][row_index].detach().cpu().numpy(),
            generator_semantic=generator_semantic_np[prompt_index],
            control=np.zeros(generator.config.control_dim, dtype=np.float32),
            control_mask=np.zeros(generator.config.control_dim, dtype=np.float32),
            prompt=np.asarray(prompts[prompt_index]),
            action=np.asarray(action),
        )
        waveform_rows.append({
            "prompt_index": prompt_index + 1,
            "prompt_en": prompts[prompt_index],
            "action": action,
            "signal_file": str(Path("signals") / signal_name),
            "valid_length": length,
            "valid_channels_json": json.dumps(channels),
            "rms": float(np.sqrt(np.mean(np.square(valid)) + 1e-10)),
            "mean_absolute_amplitude": float(np.mean(np.abs(valid))),
            "peak_absolute_amplitude": float(np.max(np.abs(valid))),
            "finite": bool(np.isfinite(valid).all()),
        })
    pd.DataFrame(waveform_rows).to_csv(
        output / "prompt_to_haptic_waveforms.csv", index=False, encoding="utf-8-sig"
    )

    action_prompt_separation = {}
    for action in args.actions:
        indices = [index for index, value in enumerate(expanded_actions) if value == action]
        action_prompt_separation[action] = mean_pairwise_distance(signal[indices])
    semantic_separation = mean_pairwise_distance(generator_semantic_np)
    rms_values = np.asarray([row["rms"] for row in waveform_rows], dtype=np.float64)
    preview = save_preview(output, prompts, expanded_actions, signal)
    ready = bool(
        np.isfinite(generator_semantic_np).all()
        and np.max(np.abs(generator_semantic_np)) <= 1.0001
        and np.isfinite(rms_values).all()
        and np.all(rms_values > 1e-8)
        and semantic_separation > 1e-5
        and all(value > 1e-7 for value in action_prompt_separation.values())
    )
    summary = {
        "completed": True,
        "evaluation_name": "Frozen Prompt-to-Haptic Waveform Diagnostic",
        "test_used": False,
        "ground_truth_vibration_used": False,
        "language_reasoner_frozen": True,
        "semantic_adapter_frozen": True,
        "haptic_generator_frozen": True,
        "codec_frozen": True,
        "diffusion_used": False,
        "critic_used": False,
        "ppo_used": False,
        "prompt_count": len(prompts),
        "actions": list(args.actions),
        "generated_waveform_count": len(waveform_rows),
        "control_policy": (
            "all-zero values with all-zero mask; real Touch controls are not connected"
        ),
        "output_semantics": (
            "six-channel normalized model-space signals; not hardware-ready commands"
        ),
        "generator_semantic_range": [
            float(generator_semantic_np.min()),
            float(generator_semantic_np.max()),
        ],
        "mean_pairwise_generator_semantic_distance": semantic_separation,
        "mean_pairwise_waveform_distance_by_action": action_prompt_separation,
        "waveform_rms_range": [float(rms_values.min()), float(rms_values.max())],
        "all_outputs_finite": bool(np.isfinite(signal).all()),
        "prompt_condition_changes_waveform": bool(
            all(value > 1e-7 for value in action_prompt_separation.values())
        ),
        "end_to_end_language_generation_ready": ready,
        "checkpoint_epochs": {
            "language_reasoner": int(language_checkpoint.get("epoch", -1)),
            "semantic_adapter": int(adapter_checkpoint.get("epoch", -1)),
        },
        "resolved_encoder_source": str(encoder_source),
        "tables": [
            "prompt_semantic_predictions.csv",
            "prompt_to_haptic_waveforms.csv",
        ],
        "preview": preview,
        "decision_rule": (
            "Proceed to residual diffusion and deployable candidate selection only "
            "when all decoded signals are finite and non-zero, adapted semantics stay "
            "inside [-1,1], and different prompts produce non-identical waveforms for "
            "each requested action. This diagnostic does not claim perceptual correctness."
        ),
        "next_step": (
            "Add Tap residual-diffusion candidates, PPO residual scales and frozen-Critic "
            "selection while retaining the deterministic candidate as a fallback."
        ),
    }
    (output / "prompt_to_haptic_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== Frozen Prompt-to-Haptic Waveform Diagnostic Complete =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
