"""Run one original paper stage in a clean workspace with explicit prerequisites."""
import argparse
import os
import subprocess
import sys

import config


def plan(stage):
    from src_clean.pipelines import train_final_codec as codec
    from src_clean.pipelines import train_final_generator as gen
    from src_clean.pipelines import train_final_prompt_semantic_adapter as adapter
    if stage == "codec":
        return codec, [], [config.CAPTION_MANIFEST, config.SIGNAL_NORMALIZATION,
                           config.PHYSICS_SEMANTIC_CSV], [codec.OUTPUT]
    if stage == "generator":
        semantics = [config.HAPTIC_SEMANTIC_ROOT / (s + "_haptic_semantic_manifest_v1.csv")
                     for s in ("train", "val")]
        return gen, [], [gen.CODEC_CHECKPOINT, config.CAPTION_MANIFEST,
                         config.SIGNAL_NORMALIZATION, *semantics], [
                         gen.LATENT_ROOT, gen.STAGE1_ROOT, gen.STAGE2_ROOT]
    cache = adapter.QWEN_DIRECT_V3_CACHE
    return adapter, ["--qwen-direct-v3"], [
        adapter.GENERATOR_CHECKPOINT, config.PHYSICS_SEMANTIC_CSV, cache,
        cache.with_name("qwen_direct_v3_train_cache_summary.json")
    ], [adapter.QWEN_DIRECT_V3_OUTPUT_ROOT]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["codec", "generator", "adapter"])
    parser.add_argument("--plan", action="store_true", help="List paths and exit without writing")
    args = parser.parse_args()
    module, flags, inputs, outputs = plan(args.stage)
    print("Entry", module.__name__)
    for path in inputs:
        print("Input" if path.is_file() else "MISSING", path)
    for path in outputs:
        print("OCCUPIED" if path.exists() else "Output", path)
    if args.plan:
        return
    if not all(p.is_file() for p in inputs):
        raise SystemExit("Required input missing. Review the paths above.")
    if any(p.exists() or p.is_symlink() for p in outputs):
        raise SystemExit("Existing output detected. Use a fresh workspace and processed data copy.")
    env = os.environ.copy()
    env["HAPTIC_DATA_ROOT"] = str(config.DATA_ROOT)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(config.PROJECT_ROOT), env.get("PYTHONPATH"))))
    subprocess.run([sys.executable, "-m", module.__name__, *flags],
                   cwd=config.PROJECT_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
