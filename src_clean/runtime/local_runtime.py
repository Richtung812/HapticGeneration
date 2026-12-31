"""Windows-local discovery only. No SSH, HTTP, package installation or hardware calls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from .frozen_prompt_service import ROOT,ENTRY,audit_assets,run_prompt
PACKAGES={"numpy":"numpy","pandas":"pandas","torch":"torch","transformers":"transformers",
    "autoawq":"awq","safetensors":"safetensors","accelerate":"accelerate",
    "sentence-transformers":"sentence_transformers","scipy":"scipy","scikit-learn":"sklearn"}

class LocalInferenceUnavailable(RuntimeError):
    def __init__(self,report):
        self.report=report
        super().__init__("Local inference not ready: "+"; ".join(report["problems"]))

def _within_project(path):
    path=Path(path).resolve()
    try:path.relative_to(ROOT.resolve());return True
    except ValueError:return False

def python_candidates(override=None,cancel=None):
    candidates=[override,ROOT/".venv/Scripts/python.exe",
        ROOT/"hardware/01_HapticLab_Qt_App/.venv/Scripts/python.exe",
        sys.executable,getattr(sys,"_base_executable",None)]
    home=Path(sys.base_prefix)/("python.exe" if os.name=="nt" else "bin/python")
    candidates.append(home)
    # Read Conda's environment metadata, selecting only SDK names referenced by this project.
    import re
    import xml.etree.ElementTree as ET
    referenced=set()
    config=ROOT/".idea/misc.xml"
    if config.is_file():
        try:
            for node in ET.parse(config).iter():
                for value in node.attrib.values():referenced.update(re.findall(r"\(([^()/]+)\)",value))
        except (OSError,ET.ParseError):pass
    conda=Path(sys.base_prefix)/"Scripts/conda.exe"
    if conda.is_file() and referenced:
        try:
            environments=_run([str(conda),"env","list","--json"],cancel=cancel,timeout=15)
            for path in environments.get("envs",[]):
                if Path(path).name in referenced:candidates.insert(1,Path(path)/"python.exe")
        except (OSError,RuntimeError,TimeoutError,ValueError):pass
    result=[];seen=set()
    for value in candidates:
        if not value:continue
        path=Path(value).expanduser().resolve();key=os.path.normcase(str(path))
        if key not in seen and path.is_file() and path.name.lower().startswith("python"):
            result.append(path);seen.add(key)
    return result

def _run(command,cancel=None,timeout=20):
    environment=os.environ.copy();environment.update(PYTHONIOENCODING="utf-8",PYTHONUTF8="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=environment,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    deadline=time.monotonic()+timeout
    try:
        while True:
            if cancel is not None and cancel.is_set():raise InterruptedError("Local model check cancelled")
            if time.monotonic()>deadline:raise TimeoutError("Local Python preflight timed out")
            try:
                out,err=process.communicate(timeout=.1);break
            except subprocess.TimeoutExpired:continue
    except BaseException:
        process.terminate()
        try:process.wait(2)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        raise
    if process.returncode:raise RuntimeError(err.decode("utf-8",errors="replace")[-2000:])
    text=out.decode("utf-8",errors="replace")
    try:return json.loads(text)
    except ValueError:pass
    rows=[line for line in text.splitlines() if line.startswith("{")]
    if not rows:raise RuntimeError("Local Python returned no preflight JSON")
    return json.loads(rows[-1])

def inspect_python(executable,cancel=None):
    code="""import sys,json,importlib.util,importlib.metadata as metadata
packages="""+repr(PACKAGES)+"""
versions={};missing=[]
for distribution,module in packages.items():
    try:available=importlib.util.find_spec(module) is not None
    except (ImportError,ValueError):available=False
    try:version=metadata.version(distribution)
    except metadata.PackageNotFoundError:version=None
    versions[distribution]=dict(available=available,version=version)
    if not available:missing.append(distribution)
gpu={}
if versions["torch"]["available"]:
    try:
        import torch
        ready=torch.cuda.is_available()
        gpu=dict(cuda_available=ready,cuda_build=torch.version.cuda,
            gpu_name=torch.cuda.get_device_name(0) if ready else None,
            total_vram_bytes=torch.cuda.get_device_properties(0).total_memory if ready else None)
    except Exception as exc:gpu=dict(cuda_probe_error=str(exc))
print(json.dumps(dict(python=sys.executable,version=sys.version,packages=versions,missing_dependencies=missing,**gpu)))
"""
    try:return _run([str(executable),"-B","-c",code],cancel=cancel)
    except (OSError,RuntimeError,TimeoutError) as exc:return dict(python=str(executable),probe_error=str(exc),missing_dependencies=list(PACKAGES))

def qwen_candidates(cache_dir=None):
    roots=[ROOT/"assets",ROOT/"workspace/models",ROOT/"models",ROOT/"workspace/.cache/huggingface"]
    problems=[]
    if cache_dir:
        if _within_project(cache_dir):roots.insert(0,Path(cache_dir))
        else:problems.append("Qwen override is outside the local generation project; not scanned: "+str(cache_dir))
    found=[];seen=set()
    for root in roots:
        if not root.is_dir():continue
        for index in root.rglob("model.safetensors.index.json"):
            parent=index.parent.resolve()
            if not _within_project(parent) or str(parent) in seen:continue
            seen.add(str(parent))
            try:
                config=json.loads((parent/"config.json").read_text(encoding="utf-8"))
                quant=config.get("quantization_config",{})
                if str(quant.get("quant_method","")).lower()!="awq" or quant.get("bits")!=4:continue
                manifest=json.loads(index.read_text(encoding="utf-8"));names=sorted(set(manifest.get("weight_map",{}).values()))
                if not names or any(not _within_project(parent/name) or not (parent/name).is_file() for name in names):continue
                if not any((parent/name).is_file() for name in ("tokenizer.json","tokenizer.model")):continue
                found.append(dict(path=str(parent),indexed_shards=names,identity_verified=False))
            except (OSError,ValueError,TypeError):continue
    return found,problems

def inspect_local(python=None,cache_dir=None,cancel=None,full_verify=True):
    inventory=audit_assets(True);snapshots,problems=qwen_candidates(cache_dir)
    probes=[inspect_python(candidate,cancel) for candidate in python_candidates(python,cancel)]
    problems += ["Missing frozen asset: "+path for path in inventory["missing_assets"]]
    problems += ["Frozen hash mismatch: "+row["path"] for row in inventory["assets"] if row["exists"] and row.get("matches_frozen") is not True]
    if not snapshots:problems.append("No complete project-local Qwen3-14B-AWQ snapshot (config.json, model.safetensors.index.json, indexed shards, tokenizer)")
    eligible=[row for row in probes if not row.get("missing_dependencies") and not row.get("probe_error")]
    if not eligible:problems.append("No inspected local Python has the required frozen inference dependencies")
    report=dict(schema="local_frozen_runtime_v1",project_root=str(ROOT),entry=str(ENTRY),
        entry_sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest() if ENTRY.is_file() else None,
        assets=inventory["assets"],missing_assets=inventory["missing_assets"],python_environments=probes,
        qwen_snapshots=snapshots,preferred_qwen_restore_directory=str(ROOT/"assets/models/Qwen3-14B-AWQ"),
        selected_python=None,model_source=None,ready=False,problems=problems,
        remote_attempted=False,inference_executed=False,hardware_accessed=False)
    history=ROOT/"workspace/runs/prompt_haptic_demo_3/asset_manifest.json"
    if history.is_file():
        data=json.loads(history.read_text(encoding="utf-8"))
        qwen=data.get("qwen_model_collection",{}).get("audit",{}).get("asset_manifest",[])
        report["historical_qwen_asset_manifest"]=qwen
        report["historical_qwen_weight_bytes"]=sum(row.get("bytes",0) for row in qwen if row.get("name","").endswith(".safetensors"))
        report["memory_note"]="Historical shard file bytes are not a measured VRAM requirement; device_map=auto loading remains unverified"
    if not ENTRY.is_file():problems.append("Frozen inference entry missing: "+str(ENTRY))
    if not problems and full_verify:
        attempts=[]
        for environment in eligible:
            for snapshot in snapshots:
                code="from src_clean.runtime.frozen_readiness import full_preflight; import json; print(json.dumps(full_preflight(model_source="+repr(snapshot["path"])+")))"
                try:
                    proof=_run([environment["python"],"-B","-c",code],cancel=cancel,timeout=180)
                    from .frozen_readiness import contract_identity
                    if proof.get("asset_hashes")!=contract_identity()["expected_hashes"] or proof.get("core_ast_verified") is not True or proof.get("cuda_available") is not True:
                        raise RuntimeError("Local frozen-chain verification proof incomplete")
                    report.update(ready=True,selected_python=environment["python"],model_source=snapshot["path"],proof=proof)
                    report["file_signature"]=file_signature(report)
                    return report
                except (OSError,RuntimeError,TimeoutError) as exc:attempts.append(str(exc))
        problems.extend(attempts or ["Full frozen preflight unavailable"])
    return report

def file_signature(report):
    paths=[ENTRY]+[Path(row["path"]) for row in report.get("assets",[]) if row.get("exists")]
    if report.get("model_source"):
        base=Path(report["model_source"])
        paths += [p for p in base.iterdir() if p.is_file()]
    return {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in paths}

def generate_local(prompt,python=None,cache_dir=None,cancel=None,on_report=None,on_progress=None,report=None):
    progress=on_progress or (lambda *args:None)
    if cancel is not None and cancel.is_set():raise InterruptedError("Inference cancelled")
    progress("connection","Checking local frozen assets and Python environments")
    cached=False
    if report and report.get("ready") and not python and not cache_dir:
        try:cached=report.get("file_signature")==file_signature(report)
        except OSError:cached=False
    if not cached:report=inspect_local(python,cache_dir,cancel)
    if on_report:on_report(report)
    if not report["ready"]:raise LocalInferenceUnavailable(report)
    if cancel is not None and cancel.is_set():raise InterruptedError("Inference cancelled")
    progress("inference","Running the existing frozen --prompt entry (Qwen/Adapter/Generator/Codec)")
    artifact=run_prompt(prompt,python=report["selected_python"],model_source=report["model_source"],cancel=cancel)
    report=dict(report);report["inference_executed"]=True
    progress("generation","Validating the newly generated six-channel NPZ")
    return artifact,report
