"""One-command launcher for the prompt-to-generator semantic adapter.

This is Stage 2 of the natural-language front end.  It reuses the frozen
MiniLM reasoner completed in Stage 1 and the existing frozen haptic generator.
Only the compact 8D-to-10D semantic bridge is trained.  Test remains untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


TRAIN_SCRIPT = (
    PROJECT_ROOT
    / "src_clean"
    / "training"
    / "train_prompt_semantic_adapter.py"
)
DATASET_ROOT = config.DATA_ROOT / "prompt_semantic_reasoner"
LANGUAGE_CHECKPOINT = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "minilm"
    / "best_prompt_semantic_reasoner.pt"
)
PHYSICS_TARGETS = config.PHYSICS_SEMANTIC_CSV
GENERATOR_CHECKPOINT = (
    config.RUN_ROOT
    / "generator_stage2_shared_high_final200_seed2028"
    / "best_semantic_haptic_generator_stage2.pt"
)
OUTPUT_ROOT = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "semantic_adapter"
)
CANDIDATE_DATASET_ROOT = (
    config.DATA_ROOT / "prompt_semantic_reasoner_all_action_robust"
)
CANDIDATE_LANGUAGE_CHECKPOINT = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "minilm_all_action_robust_partial_unfreeze_l2"
    / "best_prompt_semantic_reasoner.pt"
)
CANDIDATE_OUTPUT_ROOT = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "semantic_adapter_partial_unfreeze_l2_multiseed"
)
QWEN_DIRECT_V3_CACHE = (
    config.DATA_ROOT
    / "qwen_direct_v3_train_cache"
    / "qwen_direct_v3_train_semantics.npz"
)
QWEN_DIRECT_V3_OUTPUT_ROOT = (
    config.RUN_ROOT
    / "language_semantic_final"
    / "semantic_adapter_qwen_direct_v3_multiseed"
)
REFERENCE_ADAPTER_SUMMARY = OUTPUT_ROOT / "training_summary.json"
REFERENCE_ADAPTER_CHECKPOINT = OUTPUT_ROOT / "best_prompt_semantic_adapter.pt"
PRIMARY_CANDIDATE_SEED = 2026
MACRO_MAE_NONINFERIORITY_RATIO = 1.05
ACTION_MAE_NONINFERIORITY_RATIO = 1.10


def require(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}:\n  {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_summary(path: Path) -> dict:
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("test_used") is not False:
        raise RuntimeError("Semantic adapter must not read Test.")
    if summary.get("language_reasoner_frozen") is not True:
        raise RuntimeError("Language reasoner was not frozen.")
    if summary.get("haptic_generator_frozen") is not True:
        raise RuntimeError("Haptic generator was not frozen.")
    connectivity = summary.get("generator_connectivity", {})
    if not connectivity.get("performed") or not connectivity.get("finite"):
        raise RuntimeError("Language-to-generator connectivity check did not pass.")
    return summary


def run_adapter(
    args: argparse.Namespace,
    dataset_root: Path,
    language_checkpoint: Path | None,
    output_root: Path,
    seed: int,
    log_path: Path | None = None,
    semantic_cache: Path | None = None,
) -> dict:
    summary_path = output_root / "training_summary.json"
    if output_root.exists() and not args.overwrite_output:
        require(summary_path, "completed semantic Adapter summary")
        print(f"Using existing completed Adapter run: {output_root}")
        return audit_summary(summary_path)

    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--dataset-root",
        str(dataset_root),
        "--physics-semantic-targets",
        str(PHYSICS_TARGETS),
        "--generator-checkpoint",
        str(GENERATOR_CHECKPOINT),
        "--output",
        str(output_root),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        "0.0001",
        "--direct-anchor-loss-weight",
        "0.25",
        "--hidden-dim",
        "96",
        "--dropout",
        "0.10",
        "--residual-scale",
        "0.50",
        "--spectral-regularity-reliability",
        "0.25",
        "--patience",
        str(args.patience),
        "--seed",
        str(seed),
        "--num-workers",
        "0",
    ]
    if semantic_cache is not None:
        command.extend(["--semantic-cache", str(semantic_cache)])
    elif language_checkpoint is not None:
        command.extend(["--language-checkpoint", str(language_checkpoint)])
    else:
        raise ValueError("run_adapter requires a language checkpoint or semantic cache.")
    if args.smoke:
        command.append("--smoke")
    if args.overwrite_output:
        command.append("--overwrite")

    print("\nRUN:")
    print(" ".join(command))
    if log_path is None:
        subprocess.run(command, cwd=str(PROJECT_ROOT), check=True)
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Training output redirected to:\n{log_path}")
        with log_path.open("w", encoding="utf-8", newline="\n") as log_file:
            process = subprocess.run(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if process.returncode != 0:
            tail = log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()[-30:]
            print("\n===== Adapter Training Log Tail =====")
            print("\n".join(tail))
            raise subprocess.CalledProcessError(process.returncode, command)
    return audit_summary(summary_path)


def compare_candidate_to_reference(
    seed: int,
    candidate: dict,
    reference: dict,
) -> dict:
    candidate_validation = candidate["best_validation"]
    reference_validation = reference["best_validation"]
    macro_limit = (
        float(reference_validation["macro_mae"])
        * MACRO_MAE_NONINFERIORITY_RATIO
    )
    macro_pass = float(candidate_validation["macro_mae"]) <= macro_limit
    action_checks = {}
    for action in ("press", "tap", "slide"):
        key = f"{action}_mae"
        limit = (
            float(reference_validation[key])
            * ACTION_MAE_NONINFERIORITY_RATIO
        )
        value = float(candidate_validation[key])
        action_checks[action] = {
            "candidate_mae": value,
            "reference_mae": float(reference_validation[key]),
            "upper_limit": limit,
            "passed": value <= limit,
        }
    internal_ready = bool(candidate["semantic_adapter_ready"])
    data_shape_match = bool(
        int(candidate["train_materials"]) == int(reference["train_materials"])
        and int(candidate["val_materials"]) == int(reference["val_materials"])
        and int(candidate["train_prompts"]) == int(reference["train_prompts"])
        and int(candidate["val_prompts"]) == int(reference["val_prompts"])
    )
    passed = bool(
        internal_ready
        and data_shape_match
        and macro_pass
        and all(value["passed"] for value in action_checks.values())
    )
    return {
        "seed": int(seed),
        "candidate_best_epoch": int(candidate["best_epoch"]),
        "candidate_macro_mae": float(candidate_validation["macro_mae"]),
        "reference_macro_mae": float(reference_validation["macro_mae"]),
        "macro_mae_upper_limit": macro_limit,
        "macro_mae_noninferiority_pass": macro_pass,
        "action_mae_noninferiority": action_checks,
        "candidate_internal_adapter_ready": internal_ready,
        "reference_data_shape_match": data_shape_match,
        "passed": passed,
        "candidate_checkpoint": str(candidate["checkpoint"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[2026, 2028, 2030]
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument(
        "--partial-unfreeze-candidate",
        action="store_true",
        help=(
            "Freeze the final-two-layer MiniLM candidate and train separately "
            "named Adapter seeds. This mode cannot adopt the route or read v1/Test."
        ),
    )
    parser.add_argument(
        "--qwen-direct-v3",
        action="store_true",
        help=(
            "Train three Qwen-cache-specific Adapter seeds using only the fixed "
            "grouped split of original Train materials. Original Validation/Test "
            "and frozen free-Prompt v1/v2 evidence are not read."
        ),
    )
    args = parser.parse_args()

    require(TRAIN_SCRIPT, "semantic adapter training script")
    require(PHYSICS_TARGETS, "10D physics-semantic targets")
    require(GENERATOR_CHECKPOINT, "frozen Stage-2 haptic generator checkpoint")
    if args.partial_unfreeze_candidate and args.qwen_direct_v3:
        raise ValueError("Choose either --partial-unfreeze-candidate or --qwen-direct-v3.")

    if args.qwen_direct_v3:
        require(QWEN_DIRECT_V3_CACHE, "completed Qwen Direct v3 semantic cache")
        require(
            QWEN_DIRECT_V3_CACHE.with_name("qwen_direct_v3_train_cache_summary.json"),
            "completed Qwen Direct v3 cache summary",
        )
        seeds = [int(value) for value in args.seeds]
        if len(seeds) != len(set(seeds)):
            raise ValueError("--seeds must not contain duplicates.")
        if PRIMARY_CANDIDATE_SEED not in seeds:
            raise ValueError(
                f"Qwen v3 stability run must include primary seed {PRIMARY_CANDIDATE_SEED}."
            )
        output_root = (
            QWEN_DIRECT_V3_OUTPUT_ROOT / "smoke"
            if args.smoke else QWEN_DIRECT_V3_OUTPUT_ROOT
        )
        output_root.mkdir(parents=True, exist_ok=True)
        per_seed = []
        for seed in seeds:
            seed_output = output_root / f"seed_{seed}"
            summary = run_adapter(
                args,
                CANDIDATE_DATASET_ROOT,
                None,
                seed_output,
                seed,
                output_root / f"seed_{seed}_training.log",
                semantic_cache=QWEN_DIRECT_V3_CACHE,
            )
            if summary.get("semantic_source") != "frozen_qwen3_14b_awq_structured_cache":
                raise RuntimeError("Qwen v3 Adapter summary reports the wrong semantic source.")
            if summary.get("original_validation_used") is not False:
                raise RuntimeError("Qwen v3 Adapter unexpectedly opened original Validation.")
            per_seed.append({
                "seed": seed,
                "ready": bool(summary["semantic_adapter_ready"]),
                "best_epoch": int(summary["best_epoch"]),
                "internal_dev": summary["best_validation"],
                "checkpoint": summary["checkpoint"],
                "checkpoint_sha256": sha256_file(Path(summary["checkpoint"])),
            })
        primary = next(item for item in per_seed if item["seed"] == PRIMARY_CANDIDATE_SEED)
        ready_count = sum(bool(item["ready"]) for item in per_seed)
        required_count = max(1, (2 * len(per_seed) + 2) // 3)
        eligible = bool(
            not args.smoke and primary["ready"] and ready_count >= required_count
        )
        decision = {
            "completed": True,
            "smoke": bool(args.smoke),
            "evaluation_name": "Qwen Direct v3 Train-only Grouped-Material Adapter Screen",
            "qwen_frozen": True,
            "new_adapter_trained": True,
            "haptic_generator_frozen": True,
            "shared_high_codec_unchanged": True,
            "original_validation_used": False,
            "test_used": False,
            "frozen_free_prompt_v1_v2_read": False,
            "primary_seed_predeclared": PRIMARY_CANDIDATE_SEED,
            "seed_selection_from_results_allowed": False,
            "semantic_cache": str(QWEN_DIRECT_V3_CACHE),
            "semantic_cache_sha256": sha256_file(QWEN_DIRECT_V3_CACHE),
            "per_seed": per_seed,
            "ready_seed_count": ready_count,
            "required_ready_seed_count": required_count,
            "eligible_for_registered_human_v3_evaluation": eligible,
            "route_adopted": False,
            "decision": (
                "smoke_only"
                if args.smoke else
                "freeze_seed2026_candidate_for_prospective_human_v3"
                if eligible else
                "do_not_open_human_v3_retain_reference_route"
            ),
            "claim_boundaries": {
                "free_prompt_generalization_proven": False,
                "waveform_correctness_proven": False,
                "human_perception_tested": False,
                "real_time_touch_control_tested": False,
            },
        }
        decision_path = output_root / "qwen_direct_v3_adapter_decision.json"
        decision_path.write_text(
            json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n===== Qwen Direct v3 Adapter Screen Complete =====")
        print(json.dumps(decision, ensure_ascii=False, indent=2))
        return

    if not args.partial_unfreeze_candidate:
        require(
            DATASET_ROOT / "train_prompt_semantic_reasoner_v1.csv", "Train prompts"
        )
        require(
            DATASET_ROOT / "val_prompt_semantic_reasoner_v1.csv",
            "Validation prompts",
        )
        require(LANGUAGE_CHECKPOINT, "frozen Stage-1 language checkpoint")
        summary = run_adapter(
            args,
            DATASET_ROOT,
            LANGUAGE_CHECKPOINT,
            OUTPUT_ROOT,
            args.seed,
        )
        print("\nFinal semantic-adapter audit passed.")
        print(json.dumps({
            "semantic_adapter_ready": summary["semantic_adapter_ready"],
            "best_validation": summary["best_validation"],
            "generator_connectivity": summary["generator_connectivity"],
            "test_used": summary["test_used"],
        }, ensure_ascii=False, indent=2))
        return

    seeds = [int(value) for value in args.seeds]
    if len(seeds) != len(set(seeds)):
        raise ValueError("--seeds must not contain duplicates.")
    if PRIMARY_CANDIDATE_SEED not in seeds:
        raise ValueError(
            f"Candidate stability run must include primary seed {PRIMARY_CANDIDATE_SEED}."
        )
    require(
        CANDIDATE_DATASET_ROOT / "train_prompt_semantic_reasoner_v1.csv",
        "candidate Train prompts",
    )
    require(
        CANDIDATE_DATASET_ROOT / "val_prompt_semantic_reasoner_v1.csv",
        "candidate Validation prompts",
    )
    source_validation_path = (
        DATASET_ROOT / "val_prompt_semantic_reasoner_v1.csv"
    )
    candidate_validation_path = (
        CANDIDATE_DATASET_ROOT / "val_prompt_semantic_reasoner_v1.csv"
    )
    require(source_validation_path, "reference Validation prompts")
    if sha256_file(source_validation_path) != sha256_file(candidate_validation_path):
        raise RuntimeError(
            "Candidate and reference Validation Prompt files are not byte-identical."
        )
    require(CANDIDATE_LANGUAGE_CHECKPOINT, "partial-unfreeze Reasoner checkpoint")
    require(REFERENCE_ADAPTER_SUMMARY, "reference Adapter summary")
    require(REFERENCE_ADAPTER_CHECKPOINT, "reference Adapter checkpoint")
    reference = audit_summary(REFERENCE_ADAPTER_SUMMARY)

    candidate_output_root = (
        CANDIDATE_OUTPUT_ROOT / "smoke" if args.smoke else CANDIDATE_OUTPUT_ROOT
    )
    candidate_output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        seed_output = candidate_output_root / f"seed_{seed}"
        candidate = run_adapter(
            args,
            CANDIDATE_DATASET_ROOT,
            CANDIDATE_LANGUAGE_CHECKPOINT,
            seed_output,
            seed,
            candidate_output_root / f"seed_{seed}_training.log",
        )
        result = compare_candidate_to_reference(seed, candidate, reference)
        results.append(result)
        print("\n===== Candidate Adapter Seed Complete =====")
        print(json.dumps(result, ensure_ascii=False, indent=2))

    primary = next(
        value for value in results if value["seed"] == PRIMARY_CANDIDATE_SEED
    )
    passed_count = sum(bool(value["passed"]) for value in results)
    required_pass_count = max(1, (2 * len(results) + 2) // 3)
    eligible = bool(
        not args.smoke
        and primary["passed"]
        and passed_count >= required_pass_count
    )
    decision = {
        "completed": True,
        "smoke": bool(args.smoke),
        "evaluation_name": (
            "Partial-Unfreeze Reasoner Dedicated Adapter Train/Validation Screen"
        ),
        "reasoner_frozen": True,
        "generator_frozen": True,
        "codec_frozen": True,
        "new_adapter_trained": True,
        "validation_used_for_checkpoint_selection": True,
        "test_used": False,
        "frozen_free_prompt_v1_read": False,
        "frozen_free_prompt_v1_modified": False,
        "route_adopted": False,
        "primary_seed_predeclared": PRIMARY_CANDIDATE_SEED,
        "additional_stability_seeds": [
            value for value in seeds if value != PRIMARY_CANDIDATE_SEED
        ],
        "seed_selection_from_results_allowed": False,
        "candidate_reasoner_checkpoint": str(CANDIDATE_LANGUAGE_CHECKPOINT),
        "candidate_reasoner_checkpoint_sha256": sha256_file(
            CANDIDATE_LANGUAGE_CHECKPOINT
        ),
        "reference_adapter_checkpoint": str(REFERENCE_ADAPTER_CHECKPOINT),
        "reference_adapter_checkpoint_sha256": sha256_file(
            REFERENCE_ADAPTER_CHECKPOINT
        ),
        "reference_adapter_summary_sha256": sha256_file(
            REFERENCE_ADAPTER_SUMMARY
        ),
        "validation_prompt_table_sha256": sha256_file(
            candidate_validation_path
        ),
        "candidate_and_reference_validation_tables_byte_identical": True,
        "noninferiority_policy_registered_before_candidate_results": {
            "macro_mae_maximum_ratio_to_reference": (
                MACRO_MAE_NONINFERIORITY_RATIO
            ),
            "each_action_mae_maximum_ratio_to_reference": (
                ACTION_MAE_NONINFERIORITY_RATIO
            ),
            "primary_seed_must_pass": True,
            "minimum_seed_pass_count": required_pass_count,
        },
        "per_seed": results,
        "seed_pass_count": passed_count,
        "seed_total": len(results),
        "eligible_for_prospective_free_prompt_v2": eligible,
        "claim_boundaries": {
            "free_prompt_generalization_proven": False,
            "per_prompt_waveform_correctness_proven": False,
            "human_perception_tested": False,
            "real_time_touch_control_tested": False,
            "train_validation_semantic_bridge_only": True,
        },
        "decision": (
            "smoke_only_not_eligible_rerun_without_smoke"
            if args.smoke
            else
            "freeze_primary_candidate_and_register_new_free_prompt_v2"
            if eligible
            else "retain_frozen_v1_route_and_do_not_open_free_prompt_v2_for_this_candidate"
        ),
        "next_step": (
            "Rerun the same command without --smoke; smoke results cannot qualify a route."
            if args.smoke
            else
            "Register a newly authored and immutable free-Prompt v2 before any "
            "candidate execution; compare the frozen original and primary seed-2026 "
            "candidate end-to-end without using results for checkpoint selection."
            if eligible
            else "Do not tune on frozen v1. Diagnose Train/Validation Adapter failures "
            "or define a separately named higher-capacity language candidate."
        ),
    }
    decision_path = candidate_output_root / "candidate_adapter_decision.json"
    decision_path.write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== Dedicated Candidate Adapter Screen Complete =====")
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

