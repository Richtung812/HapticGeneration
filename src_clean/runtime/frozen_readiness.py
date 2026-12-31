"""Verify the existing frozen inference chain without training or generating a signal."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
ENTRY=ROOT/"src_clean/pipelines/train_final_slide_friction_grounding.py"
ROLES=("adapter_seed2026","shared_high_codec","grounded_generator_2026","grounded_generator_2028",
       "grounded_generator_2030","adapter_decision","signal_normalization","latent_normalization_2026",
       "latent_normalization_2028","latent_normalization_2030","qwen_model_collection")

def contract_identity():
    text=ENTRY.read_text(encoding="utf-8-sig").replace("\r\n","\n")
    constants={}
    for node in ast.parse(text).body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ("PROMPT_EXPECTED_SHA256","PROMPT_FROZEN_SOURCE_CONTRACT"):
                    constants[target.id]=ast.literal_eval(node.value)
    expected=constants["PROMPT_EXPECTED_SHA256"]
    from .model_control import CHANNELS,ATTRIBUTES
    identity=dict(entry_canonical_sha256=hashlib.sha256(text.encode()).hexdigest(),
        expected_hashes={role:expected[role] for role in ROLES},
        core_contract=constants["PROMPT_FROZEN_SOURCE_CONTRACT"],channels=CHANNELS,attributes=ATTRIBUTES,
        actions=["press","tap","slide"],sample_rate_hz=10000,seeds=[2026,2028,2030],
        chain=["Qwen3-14B-AWQ","Semantic Adapter","Action Generator","Shared-High Codec"],
        training_enabled=False,hardware_control=False)
    identity["chain_id"]=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    return identity

def full_preflight(cache_dir=None,model_source=None):
    # Fast missing-asset check happens before importing torch or any pipeline code.
    from .frozen_prompt_service import audit_assets
    inventory=audit_assets(True)
    if inventory["missing_assets"]:raise FileNotFoundError("Frozen assets missing: "+"; ".join(inventory["missing_assets"]))
    if any(row.get("matches_frozen") is not True for row in inventory["assets"]):raise RuntimeError("Frozen asset hash mismatch")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    name="_haptic_frozen_readonly_preflight"
    spec=importlib.util.spec_from_file_location(name,ENTRY);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module)
    source=module.prompt_audit_source_contract()
    resolved=module.prompt_preflight_assets(ROOT,SimpleNamespace(**vars(module)),str(model_source) if model_source else "Qwen/Qwen3-14B-AWQ",
        Path(cache_dir).expanduser() if cache_dir else Path.home()/".cache/huggingface")
    if not module.torch.cuda.is_available():raise RuntimeError("CUDA unavailable in the selected frozen-model Python environment")
    from importlib import metadata
    for package in ("transformers","autoawq"):metadata.version(package)
    hashes={role:resolved[role]["sha256"] for role in ROLES}
    if hashes!=contract_identity()["expected_hashes"]:raise RuntimeError("Frozen chain hash set differs")
    return dict(asset_hashes=hashes,core_ast_verified=source["embedded_core_ast_verified"],
        cuda_available=True,gpu_name=module.torch.cuda.get_device_name(0),python=sys.executable,
        qwen_source=resolved["resolved_paths"]["qwen_model_source"],
        runtime_dependency_files=source["runtime_dependency_files"],verified_at_unix=time.time(),
        model_loaded=False,inference_executed=False)
