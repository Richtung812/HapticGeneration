"""Portable paths for already processed haptic signals and local run outputs."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE = PROJECT_ROOT / "workspace"
RUN_ROOT = WORKSPACE / "runs"
REPORT_ROOT = WORKSPACE / "reports"
CHECKPOINT_ROOT = WORKSPACE / "checkpoints"
ASSET_ROOT = PROJECT_ROOT / "assets"
DATA_ROOT = Path(os.environ.get("HAPTIC_DATA_ROOT", PROJECT_ROOT.parent / "ProcessedData")).expanduser().resolve()
CAPTION_ROOT = DATA_ROOT / "captions"
CAPTION_MANIFEST = CAPTION_ROOT / "final_training_manifest_v5.csv"
VIBRATION_ROOT = DATA_ROOT / "vibration"
VIBRATION_METADATA = VIBRATION_ROOT / "preprocessing_metadata"
SIGNAL_NORMALIZATION = VIBRATION_METADATA / "normalization_stats_vibration_v2_train_only.json"
PHYSICS_SEMANTIC_ROOT = DATA_ROOT / "physics_semantics"
PHYSICS_SEMANTIC_CSV = PHYSICS_SEMANTIC_ROOT / "material_physics_semantic_targets_v1.csv"
HAPTIC_SEMANTIC_ROOT = DATA_ROOT / "haptic_semantics"
