# -*- coding: utf-8 -*-
"""Frozen all-action regression audit for the Qwen-distilled MiniLM Reasoner.

This is a no-training gate between language repair and Slide physical training.
It compares the original and Qwen-distilled Reasoners while keeping the
semantic adapter, three deterministic-generator checkpoints, Shared-High
codec, controls and all downstream modules fixed.

The audit answers only whether short counterfactual Prompt changes survive the
complete Prompt -> semantic -> latent -> waveform path for Press, Tap and
Slide.  It does not claim that the physical direction is correct and it never
reads Validation/Test target signals.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src_clean.data.dataset import CONTROL_NAMES  # noqa: E402
from src_clean.evaluation.evaluate_prompt_to_haptic_waveforms import load_adapter  # noqa: E402
from src_clean.models.codec_base import (  # noqa: E402
    ACTION_TO_ID,
    ACTION_VALID_CHANNELS,
    ACTION_VALID_LENGTH,
)
from src_clean.models.prompt_semantic_adapter import (  # noqa: E402
    GENERATOR_SEMANTIC_NAMES,
    PROMPT_ATTRIBUTE_NAMES,
)
from src_clean.training.train_prompt_semantic_adapter import (  # noqa: E402
    encode_prompts,
    load_reasoner,
)
from src_clean.utils.model_io import (  # noqa: E402
    denormalize,
    load_codec,
    load_generator,
    load_latent_stats,
)


SEEDS = (2026, 2028, 2030)
ORIGINAL_REASONER = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "minilm"
    / "best_prompt_semantic_reasoner.pt"
)
CANDIDATE_REASONER = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "minilm_mask_robust"
    / "best_prompt_semantic_reasoner.pt"
)
ADAPTER_CHECKPOINT = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "semantic_adapter"
    / "best_prompt_semantic_adapter.pt"
)
CODEC_CHECKPOINT = (
    config.RUN_ROOT
    / "experiment3_shared_high_final"
    / "final_shared_high_200"
    / "best_shared_high_experiment3_final_shared_high.pt"
)
DEFAULT_OUTPUT = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "all_action_qwen_reasoner_regression"
)


# Two short paraphrases per level.  The action is supplied separately to the
# generator; it is included here only to define which physical path is audited.
PROMPT_SUITES: dict[str, dict[str, dict[str, list[str]]]] = {
    "press": {
        "hardness": {
            "levels": {
                "0": ["A very soft material.", "Soft and easy to press."],
                "1": [
                    "A moderately firm material.",
                    "It has moderate hardness under pressing contact.",
                ],
                "2": ["A very hard material.", "Hard and difficult to press."],
            }
        },
        "deformation": {
            "levels": {
                "0": ["Almost no deformation.", "It barely changes shape."],
                "1": ["Moderate deformation.", "It changes shape somewhat."],
                "2": ["Highly deformable.", "It deforms very easily."],
            }
        },
        "rebound": {
            "levels": {
                "0": ["Almost no rebound.", "It recovers very slowly."],
                "1": ["Moderate rebound.", "It partly springs back."],
                "2": ["Strong rebound.", "It springs back quickly."],
            }
        },
    },
    "tap": {
        "hardness": {
            "levels": {
                "0": ["A very soft material.", "Soft under a light tap."],
                "1": ["A moderately firm material.", "Moderately firm when tapped."],
                "2": ["A very hard material.", "Hard under a light tap."],
            }
        },
        "rebound": {
            "levels": {
                "0": ["Almost no rebound.", "Very little spring-back."],
                "1": ["Moderate rebound.", "Some spring-back response."],
                "2": ["Strong rebound.", "A highly springy response."],
            }
        },
    },
    "slide": {
        "friction": {
            "levels": {
                "0": ["A low-friction surface.", "Easy to slide across."],
                "1": ["A surface with moderate friction.", "Some sliding resistance."],
                "2": ["A high-friction surface.", "Strongly resists sliding."],
            }
        },
        "roughness": {
            "levels": {
                "0": ["A very smooth surface.", "Almost no surface roughness."],
                "1": ["A moderately rough surface.", "Some surface roughness."],
                "2": ["A very rough surface.", "A strongly abrasive texture."],
            }
        },
        "grain": {
            "levels": {
                "0": ["Almost no gritty sensation.", "A nearly grain-free texture."],
                "1": ["A moderately grainy texture.", "Some granular sensation."],
                "2": ["A strongly gritty texture.", "Pronounced graininess."],
            }
        },
        "texture_scale_proxy": {
            "levels": {
                "0": ["A fine-scale texture.", "Tiny surface features."],
                "1": ["A medium-scale texture.", "Moderately sized surface features."],
                "2": ["A large-scale texture.", "Broad surface features."],
            }
        },
        "spectral_regularity_proxy": {
            "levels": {
                "0": ["An irregular texture pattern.", "Random feature spacing."],
                "1": ["A partly regular texture.", "Moderate pattern consistency."],
                "2": ["A highly regular texture.", "A uniform repeating pattern."],
            }
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen Press/Tap/Slide language regression audit."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--force-bin", type=int, default=2, choices=range(5))
    parser.add_argument("--speed-bin", type=int, default=3, choices=range(6))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--original-reasoner", type=Path, default=ORIGINAL_REASONER)
    parser.add_argument("--candidate-reasoner", type=Path, default=CANDIDATE_REASONER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}:\n  {path}")


def prepare_output(path: Path, overwrite: bool) -> Path:
    path = path.resolve()
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {path}\nUse --overwrite.")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True, exist_ok=False)
    return path


def generator_paths(seed: int) -> tuple[Path, Path]:
    generator = (
        config.RUN_ROOT
        / f"generator_stage2_deployable_slide_condition_proxy_full_from_epoch1_seed{seed}"
        / "best_semantic_haptic_generator_stage2.pt"
    )
    latent_stats = (
        config.RUN_ROOT
        / f"generator_latent_deployable_slide_condition_proxy_seed{seed}"
        / "latent_normalization_train_only.npz"
    )
    return generator, latent_stats


def flatten_prompts() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    prompt_index = 0
    for action, action_suites in PROMPT_SUITES.items():
        for attribute, spec in action_suites.items():
            for level_text, prompts in spec["levels"].items():
                level = int(level_text)
                for variant, prompt in enumerate(prompts, start=1):
                    rows.append(
                        {
                            "prompt_index": prompt_index,
                            "action": action,
                            "attribute": attribute,
                            "requested_level": level,
                            "variant": variant,
                            "prompt_en": prompt,
                        }
                    )
                    prompt_index += 1
    return pd.DataFrame(rows)


def normalized_controls(
    frame: pd.DataFrame,
    normalization: dict[str, Any],
    force_bin: int,
    speed_bin: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    control = np.zeros((len(frame), len(CONTROL_NAMES)), dtype=np.float32)
    mask = np.zeros_like(control)
    slide = frame["action"].eq("slide").to_numpy()
    raw = {"force_bin": float(force_bin), "speed_bin": float(speed_bin)}
    for index, name in enumerate(CONTROL_NAMES[:2]):
        stats = normalization["control"][name]
        mean = float(stats["mean"])
        std = max(float(stats["std"]), 1e-6)
        control[slide, index] = np.clip((raw[name] - mean) / std, -8.0, 8.0)
        mask[slide, index] = 1.0
    return torch.as_tensor(control, device=device), torch.as_tensor(mask, device=device)


def encode_with_reasoner(
    checkpoint_path: Path,
    prompt_frame: pd.DataFrame,
    adapter,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, dict[str, Any], str]:
    tokenizer, reasoner, checkpoint, encoder_source = load_reasoner(
        checkpoint_path, device
    )
    text = pd.DataFrame({"prompt_en": prompt_frame["prompt_en"].tolist()})
    max_length = int(checkpoint["model_config"].get("max_length", 64))
    with torch.no_grad():
        level_probability, mask_probability = encode_prompts(
            text, tokenizer, reasoner, device, batch_size, max_length
        )
        level_probability = level_probability.to(device)
        mask_probability = mask_probability.to(device)
        adapted = adapter(level_probability, mask_probability)
    prompt_semantic = adapted["prompt_semantic"].detach().cpu().numpy()
    generator_semantic = adapted["generator_semantic"].detach()
    return (
        prompt_semantic,
        mask_probability.detach().cpu().numpy(),
        generator_semantic.cpu().numpy(),
        generator_semantic,
        checkpoint,
        str(encoder_source),
    )


@torch.no_grad()
def decode_all_actions(
    seed: int,
    generator_checkpoint: Path,
    latent_normalization: Path,
    codec,
    prompt_frame: pd.DataFrame,
    generator_semantic: torch.Tensor,
    control: torch.Tensor,
    control_mask: torch.Tensor,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    generator = load_generator(generator_checkpoint, device)
    if str(generator.config.control_injection) != "early_fusion":
        raise RuntimeError(f"Seed {seed} is not an early-fusion F/S generator.")
    latent_stats = load_latent_stats(latent_normalization)
    rows: list[dict[str, Any]] = []
    signals: dict[int, np.ndarray] = {}
    for action in ("press", "tap", "slide"):
        indices = np.flatnonzero(prompt_frame["action"].eq(action).to_numpy())
        if len(indices) == 0:
            continue
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=device)
        count = len(indices)
        action_value = ACTION_TO_ID[action]
        action_id = torch.full((count,), action_value, dtype=torch.long, device=device)
        prediction = generator(
            generator_semantic.index_select(0, index_tensor),
            action_id,
            control.index_select(0, index_tensor),
            control_mask.index_select(0, index_tensor),
        )
        factors = {
            name: denormalize(
                prediction[name],
                action_id,
                latent_stats[f"{name}_mean"],
                latent_stats[f"{name}_std"],
            )
            for name in ("z_material", "z_low", "z_high")
        }
        time_mask = torch.ones((count, 5000), dtype=torch.float32, device=device)
        channel_mask = torch.zeros((count, 6), dtype=torch.float32, device=device)
        channel_mask[:, ACTION_VALID_CHANNELS[action]] = 1.0
        decoded = codec.decode_action(action, factors, time_mask, channel_mask)
        decoded_np = decoded.detach().cpu().numpy().astype(np.float32)
        z_material = prediction["z_material"].detach().cpu().numpy()
        for local_index, global_index in enumerate(indices):
            signals[int(global_index)] = decoded_np[local_index]
            rows.append(
                {
                    "seed": int(seed),
                    "prompt_index": int(global_index),
                    "z_material_json": json.dumps(z_material[local_index].tolist()),
                }
            )
    return pd.DataFrame(rows), signals


def rms_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(left) - np.asarray(right)))))


def within_level_distance(frame: pd.DataFrame, columns: list[str]) -> float:
    values: list[float] = []
    for _, group in frame.groupby("requested_level"):
        array = group.sort_values("variant")[columns].to_numpy(dtype=np.float64)
        if len(array) >= 2:
            values.append(rms_distance(array[0], array[1]))
    return float(np.mean(values)) if values else 0.0


def monotonic(means: np.ndarray, minimum_gap: float = 0.05) -> bool:
    return bool(
        means.shape == (3,)
        and means[1] - means[0] >= minimum_gap
        and means[2] - means[1] >= minimum_gap
    )


def summarize_reasoner(
    reasoner_name: str,
    prompt_frame: pd.DataFrame,
    prompt_semantic: np.ndarray,
    mask_probability: np.ndarray,
    generator_semantic_np: np.ndarray,
    decoded_rows: pd.DataFrame,
    signal_by_seed: dict[int, dict[int, np.ndarray]],
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    semantic_rows: list[dict[str, Any]] = []
    for index, source in prompt_frame.iterrows():
        row = dict(source)
        row["reasoner"] = reasoner_name
        for axis, name in enumerate(PROMPT_ATTRIBUTE_NAMES):
            row[f"prompt_{name}"] = float(prompt_semantic[index, axis])
            row[f"mask_{name}"] = float(mask_probability[index, axis])
        for axis, name in enumerate(GENERATOR_SEMANTIC_NAMES):
            row[f"generator_{name}"] = float(generator_semantic_np[index, axis])
        semantic_rows.append(row)
    per_prompt = pd.DataFrame(semantic_rows)
    generator_columns = [f"generator_{name}" for name in GENERATOR_SEMANTIC_NAMES]
    summary_rows: list[dict[str, Any]] = []
    for action, suites in PROMPT_SUITES.items():
        for attribute in suites:
            selected = per_prompt[
                per_prompt["action"].eq(action)
                & per_prompt["attribute"].eq(attribute)
            ].copy()
            language_means = (
                selected.groupby("requested_level")[f"prompt_{attribute}"]
                .mean()
                .reindex(range(3))
                .to_numpy(dtype=float)
            )
            mask_min = float(selected[f"mask_{attribute}"].min())
            language_pass = monotonic(language_means) and mask_min >= 0.50
            generator_centroids = (
                selected.groupby("requested_level")[generator_columns]
                .mean()
                .reindex(range(3))
            )
            adapter_endpoint = rms_distance(
                generator_centroids.iloc[0].to_numpy(),
                generator_centroids.iloc[2].to_numpy(),
            )
            adapter_within = within_level_distance(selected, generator_columns)
            adapter_pass = bool(adapter_endpoint >= max(0.01, 1.5 * adapter_within))
            latent_responses: list[float] = []
            waveform_responses: list[float] = []
            action_channels = ACTION_VALID_CHANNELS[action]
            action_length = ACTION_VALID_LENGTH[action]
            for seed in seeds:
                seed_rows = decoded_rows[
                    decoded_rows["seed"].eq(seed)
                    & decoded_rows["prompt_index"].isin(selected["prompt_index"])
                ]
                latent_centroids: dict[int, np.ndarray] = {}
                waveform_centroids: dict[int, np.ndarray] = {}
                for level in range(3):
                    level_indices = selected[
                        selected["requested_level"].eq(level)
                    ]["prompt_index"].astype(int).tolist()
                    z_values = []
                    waveforms = []
                    for prompt_index in level_indices:
                        match = seed_rows[seed_rows["prompt_index"].eq(prompt_index)]
                        if len(match) != 1:
                            raise RuntimeError(
                                f"Missing decoded row: {reasoner_name}/{seed}/{prompt_index}"
                            )
                        z_values.append(
                            np.asarray(json.loads(match.iloc[0]["z_material_json"]), dtype=np.float64)
                        )
                        waveforms.append(signal_by_seed[seed][prompt_index])
                    latent_centroids[level] = np.mean(np.stack(z_values), axis=0)
                    waveform_centroids[level] = np.mean(np.stack(waveforms), axis=0)
                latent_responses.append(
                    rms_distance(latent_centroids[0], latent_centroids[2])
                )
                low = waveform_centroids[0][action_channels, :action_length]
                high = waveform_centroids[2][action_channels, :action_length]
                waveform_responses.append(
                    float(
                        np.mean(np.abs(high - low))
                        / max(np.mean(np.abs(low)), 1e-8)
                    )
                )
            latent_endpoint = float(np.mean(latent_responses))
            waveform_endpoint = float(np.mean(waveform_responses))
            latent_pass = bool(latent_endpoint >= 1e-3)
            waveform_pass = bool(waveform_endpoint >= 0.005)
            complete = bool(language_pass and adapter_pass and latent_pass and waveform_pass)
            summary_rows.append(
                {
                    "reasoner": reasoner_name,
                    "action": action,
                    "attribute": attribute,
                    "mask_probability_min": mask_min,
                    "language_low_mean": float(language_means[0]),
                    "language_mid_mean": float(language_means[1]),
                    "language_high_mean": float(language_means[2]),
                    "language_monotonic_pass": language_pass,
                    "adapter_endpoint_rms": adapter_endpoint,
                    "adapter_within_level_paraphrase_rms": adapter_within,
                    "adapter_response_pass": adapter_pass,
                    "z_material_endpoint_rms_mean_over_seeds": latent_endpoint,
                    "latent_response_pass": latent_pass,
                    "waveform_endpoint_relative_l1_mean_over_seeds": waveform_endpoint,
                    "waveform_response_pass": waveform_pass,
                    "complete_path_active": complete,
                }
            )
    return per_prompt, pd.DataFrame(summary_rows)


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    required = (
        (args.original_reasoner, "original Reasoner"),
        (args.candidate_reasoner, "Qwen-distilled candidate Reasoner"),
        (ADAPTER_CHECKPOINT, "semantic adapter"),
        (CODEC_CHECKPOINT, "Shared-High codec"),
        (config.SIGNAL_NORMALIZATION, "Train-only signal/control normalization"),
    )
    for path, label in required:
        require(Path(path), label)
    resolved_generators: list[tuple[int, Path, Path]] = []
    for seed in args.seeds:
        generator, stats = generator_paths(int(seed))
        require(generator, f"early-fusion generator seed {seed}")
        require(stats, f"latent normalization seed {seed}")
        resolved_generators.append((int(seed), generator, stats))

    output = prepare_output(args.output, args.overwrite)
    np.random.seed(2026)
    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalization = json.loads(config.SIGNAL_NORMALIZATION.read_text(encoding="utf-8"))
    prompts = flatten_prompts()
    adapter, adapter_checkpoint = load_adapter(ADAPTER_CHECKPOINT, device)
    adapter.eval()
    codec = load_codec(CODEC_CHECKPOINT, device)
    codec.eval()
    control, control_mask = normalized_controls(
        prompts, normalization, args.force_bin, args.speed_bin, device
    )

    all_prompt_frames: list[pd.DataFrame] = []
    all_axis_frames: list[pd.DataFrame] = []
    checkpoint_epochs: dict[str, int] = {}
    encoder_sources: dict[str, str] = {}
    all_finite = True
    for reasoner_name, checkpoint_path in (
        ("original", Path(args.original_reasoner)),
        ("qwen_distilled", Path(args.candidate_reasoner)),
    ):
        (
            prompt_semantic,
            mask_probability,
            generator_semantic_np,
            generator_semantic,
            checkpoint,
            encoder_source,
        ) = encode_with_reasoner(
            checkpoint_path, prompts, adapter, device, args.batch_size
        )
        checkpoint_epochs[reasoner_name] = int(checkpoint.get("epoch", -1))
        encoder_sources[reasoner_name] = encoder_source
        decoded_frames: list[pd.DataFrame] = []
        signal_by_seed: dict[int, dict[int, np.ndarray]] = {}
        for seed, generator_checkpoint, stats in resolved_generators:
            decoded, signals = decode_all_actions(
                seed,
                generator_checkpoint,
                stats,
                codec,
                prompts,
                generator_semantic,
                control,
                control_mask,
                device,
            )
            decoded_frames.append(decoded)
            signal_by_seed[seed] = signals
            all_finite = all_finite and all(
                np.isfinite(value).all() for value in signals.values()
            )
        all_finite = bool(
            all_finite
            and np.isfinite(prompt_semantic).all()
            and np.isfinite(mask_probability).all()
            and np.isfinite(generator_semantic_np).all()
        )
        per_prompt, axis_summary = summarize_reasoner(
            reasoner_name,
            prompts,
            prompt_semantic,
            mask_probability,
            generator_semantic_np,
            pd.concat(decoded_frames, ignore_index=True),
            signal_by_seed,
            [int(value) for value in args.seeds],
        )
        all_prompt_frames.append(per_prompt)
        all_axis_frames.append(axis_summary)

    per_prompt = pd.concat(all_prompt_frames, ignore_index=True)
    axes = pd.concat(all_axis_frames, ignore_index=True)
    original = axes[axes["reasoner"].eq("original")].set_index(["action", "attribute"])
    candidate = axes[axes["reasoner"].eq("qwen_distilled")].set_index(["action", "attribute"])
    comparison = original[["complete_path_active", "waveform_endpoint_relative_l1_mean_over_seeds"]].join(
        candidate[["complete_path_active", "waveform_endpoint_relative_l1_mean_over_seeds"]],
        lsuffix="_original",
        rsuffix="_candidate",
        how="outer",
    ).reset_index()
    comparison["active_path_lost"] = (
        comparison["complete_path_active_original"]
        & ~comparison["complete_path_active_candidate"]
    )
    comparison["candidate_to_original_waveform_response_ratio"] = (
        comparison["waveform_endpoint_relative_l1_mean_over_seeds_candidate"]
        / comparison["waveform_endpoint_relative_l1_mean_over_seeds_original"].clip(lower=1e-12)
    )

    candidate_reset = candidate.reset_index()
    action_requirements = {"press": 3, "tap": 2, "slide": 4}
    per_action: dict[str, Any] = {}
    for action, required_count in action_requirements.items():
        selected = candidate_reset[candidate_reset["action"].eq(action)]
        active = int(selected["complete_path_active"].sum())
        lost = int(comparison[comparison["action"].eq(action)]["active_path_lost"].sum())
        per_action[action] = {
            "attributes_checked": int(len(selected)),
            "candidate_complete_path_active_count": active,
            "required_active_count": int(required_count),
            "original_active_paths_lost": lost,
            "passed": bool(active >= required_count and lost == 0),
        }
    regression_passed = bool(
        all_finite and all(value["passed"] for value in per_action.values())
    )

    per_prompt.to_csv(
        output / "all_action_language_regression_per_prompt.csv",
        index=False,
        encoding="utf-8-sig",
    )
    axes.to_csv(
        output / "all_action_language_regression_axis_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison.to_csv(
        output / "all_action_language_regression_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "completed": True,
        "evaluation_name": "Frozen All-Action Qwen-Distilled Reasoner Regression Gate",
        "new_model_trained": False,
        "validation_signal_used": False,
        "test_used": False,
        "qwen_runtime_used": False,
        "prompt_gate_policy": (
            "Primary axes use explicit single-attribute counterfactual Prompts. "
            "The ambiguous phrase 'Some resistance when pressed.' is excluded "
            "because it can denote hardness, deformation resistance or contact force."
        ),
        "reasoners_compared": ["original", "qwen_distilled"],
        "semantic_adapter_frozen": True,
        "generator_frozen": True,
        "codec_frozen": True,
        "diffusion_used": False,
        "critic_used": False,
        "ppo_used": False,
        "seeds": [int(value) for value in args.seeds],
        "slide_condition": {
            "force_bin": int(args.force_bin),
            "speed_bin": int(args.speed_bin),
            "status": "offline achieved-condition labels; not a real-time Touch claim",
        },
        "checkpoint_epochs": checkpoint_epochs,
        "resolved_encoder_sources": encoder_sources,
        "semantic_adapter_epoch": int(adapter_checkpoint.get("epoch", -1)),
        "all_outputs_finite": bool(all_finite),
        "per_action": per_action,
        "all_action_regression_passed": regression_passed,
        "decision": (
            "freeze_language_front_end_and_train_slide_friction_grounding"
            if regression_passed
            else "retain_current_models_and_inspect_failed_action_attribute"
        ),
        "interpretation": (
            "Passing proves that short Prompt changes remain observable through each "
            "frozen action path. It does not prove physical or perceptual correctness."
        ),
        "next_step": (
            "Freeze both language models in deployment (use the distilled MiniLM, not Qwen at runtime) "
            "and run one Slide-only friction direction/range constrained generator experiment."
            if regression_passed
            else "Do not train the generator yet. Inspect only the failed action/attribute rows."
        ),
        "files": [
            "all_action_language_regression_per_prompt.csv",
            "all_action_language_regression_axis_summary.csv",
            "all_action_language_regression_comparison.csv",
        ],
    }
    (output / "all_action_language_regression_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== All-Action Language Regression Gate Complete =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
