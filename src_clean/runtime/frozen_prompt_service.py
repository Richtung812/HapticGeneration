"""Optional localhost inference bridge; calls ONLY the existing frozen --prompt entry."""
import argparse
import ast
import importlib.metadata
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[2]
ENTRY=ROOT/"src_clean/pipelines/train_final_slide_friction_grounding.py"
REQUIRED=[
"workspace/runs/language_semantic_final/semantic_adapter_qwen_direct_v3_multiseed/seed_2026/best_prompt_semantic_adapter.pt",
"workspace/runs/experiment3_shared_high_final/final_shared_high_200/best_shared_high_experiment3_final_shared_high.pt",
"workspace/runs/slide_friction_grounding/seed2026/best_slide_friction_grounded_generator.pt",
"workspace/runs/slide_friction_grounding/seed2028/best_slide_friction_grounded_generator.pt",
"workspace/runs/slide_friction_grounding/seed2030/best_slide_friction_grounded_generator.pt"]
def preflight():
    return [name for name in REQUIRED if not (ROOT/name).is_file()]
def audit_assets(hash_assets=False):
    """Read-only inventory, without importing torch/Qwen or claiming CUDA readiness."""
    expected={}
    if ENTRY.is_file():
        for node in ast.parse(ENTRY.read_text(encoding="utf-8-sig")).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="PROMPT_EXPECTED_SHA256" for t in node.targets):
                expected=ast.literal_eval(node.value)
    roles=["adapter_seed2026","shared_high_codec","grounded_generator_2026","grounded_generator_2028","grounded_generator_2030"]
    extras=[("adapter_decision","workspace/runs/language_semantic_final/semantic_adapter_qwen_direct_v3_multiseed/qwen_direct_v3_adapter_decision.json"),
        ("signal_normalization","workspace/data/vibration/preprocessing_metadata/normalization_stats_vibration_v2_train_only.json")]
    extras += [("latent_normalization_"+str(seed),f"workspace/runs/generator_latent_deployable_slide_condition_proxy_seed{seed}/latent_normalization_train_only.npz") for seed in (2026,2028,2030)]
    assets=[]
    for role,name in list(zip(roles,REQUIRED))+extras:
        path=ROOT/name;row=dict(role=role,path=str(path),exists=path.is_file(),expected_sha256=expected.get(role))
        if row["exists"]:
            row["bytes"]=path.stat().st_size
            if hash_assets:
                digest=hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
                row["sha256"]=digest.hexdigest()
                row["matches_frozen"]=row["sha256"]==row["expected_sha256"] if row["expected_sha256"] else None
        assets.append(row)
    versions={}
    for package in ("torch","transformers","numpy","autoawq"):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    return dict(schema="frozen_prompt_health_v1",root=str(ROOT),python=sys.executable,
        entry_exists=ENTRY.is_file(),entry_sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest() if ENTRY.is_file() else None,
        assets=assets,missing_assets=[r["path"] for r in assets if not r["exists"]],
        versions=versions,qwen_cache_and_cuda_verified=False,inference_executed=False,
        readiness="inventory_only_full_frozen_audit_runs_before_inference")

def run_prompt(prompt,python=None,cache_dir=None,cancel=None,timeout=600,model_source=None):
    if not isinstance(prompt,str) or not 1<=len(prompt.strip())<=4000:raise ValueError("Prompt length must be 1..4000")
    missing=preflight()
    if missing:raise FileNotFoundError("Frozen assets missing: "+"; ".join(missing))
    output=ROOT/"workspace/runs"/("gui_prompt_"+uuid.uuid4().hex)
    command=[python or sys.executable,"-B",str(ENTRY),"--prompt",prompt.strip(),"--output",str(output)]
    if cache_dir:command+=["--qwen-cache-dir",str(cache_dir)]
    if model_source:command+=["--qwen-model",str(model_source)]
    log_path=ROOT/"workspace/runs"/("gui_inference_"+uuid.uuid4().hex+".log")
    environment=os.environ.copy();environment["HF_HUB_OFFLINE"]="1";environment["TRANSFORMERS_OFFLINE"]="1";environment["PYTHONIOENCODING"]="utf-8";environment["PYTHONUTF8"]="1"
    with log_path.open("x",encoding="utf-8") as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=environment,
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        deadline=time.monotonic()+timeout
        try:
            while process.poll() is None:
                if cancel is not None and cancel.is_set():raise InterruptedError("Inference cancelled")
                if time.monotonic()>deadline:raise TimeoutError("Frozen inference timeout")
                time.sleep(.1)
        except BaseException:
            process.terminate()
            try:process.wait(timeout=3)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            raise
        if process.returncode:raise RuntimeError("Frozen inference failed; see "+str(log_path))
    summary=json.loads((output/"run_summary.json").read_text(encoding="utf-8"))
    if summary.get("status")!="ok" or summary.get("training_run") is not False:
        raise RuntimeError("Inference abstained or invalid result: "+str(summary.get("status")))
    artifact=output/"signals/seed_2026.npz"
    if not artifact.is_file():raise FileNotFoundError("Inference did not emit seed_2026 NPZ")
    return artifact
def make_server(port=8790,cache_dir=None):
    gate=threading.Lock();jobs={};jobs_lock=threading.Lock()
    def execute(job,prompt):
        try:
            artifact=run_prompt(prompt,cache_dir=cache_dir,cancel=job["cancel"])
            from .model_control import load_model_plan
            plan=load_model_plan(artifact)
            if plan["prompt"].strip()!=prompt.strip():raise ValueError("Generated Prompt mismatch")
            content=artifact.read_bytes()
            if hashlib.sha256(content).hexdigest()!=plan["input_sha256"]:raise ValueError("Artifact changed after validation")
            result=dict(schema="frozen_prompt_result_v1",npz_base64=base64.b64encode(content).decode(),
                npz_sha256=hashlib.sha256(content).hexdigest(),source_path=str(artifact),
                action=plan["action"],attributes=plan["attributes"],generator_seed=plan["generator_seed"],
                physical_mapping_calibrated=False)
            with jobs_lock:job.update(state="completed",result=result)
        except Exception as exc:
            with jobs_lock:job.update(state="failed",error=str(exc))
        finally:gate.release()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,value):
            data=json.dumps(value).encode();self.send_response(status)
            self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(data)))
            self.end_headers();self.wfile.write(data)
        def do_POST(self):
            if self.path=="/generate":
                try:length=int(self.headers.get("Content-Length","0"))
                except ValueError:self.reply(400,dict(error="Invalid length"));return
                if not 1<=length<=32768:self.reply(413,dict(error="Request too large"));return
                try:prompt=json.loads(self.rfile.read(length))["prompt"]
                except Exception:self.reply(400,dict(error="Invalid request"));return
                if not isinstance(prompt,str) or not 1<=len(prompt.strip())<=4000:self.reply(400,dict(error="Invalid Prompt"));return
                if not gate.acquire(False):self.reply(409,dict(error="Model busy"));return
                identity=uuid.uuid4().hex;job=dict(state="running",cancel=threading.Event())
                with jobs_lock:
                    # Keep a bounded set of completed jobs.
                    if len(jobs)>32:
                        for key in list(jobs):
                            if jobs[key]["state"]!="running":jobs.pop(key);break
                    jobs[identity]=job
                threading.Thread(target=execute,args=(job,prompt),daemon=True).start()
                self.reply(202,dict(job_id=identity));return
            if self.path.startswith("/cancel/"):
                identity=self.path.rsplit("/",1)[-1]
                with jobs_lock:job=jobs.get(identity)
                if job:job["cancel"].set()
                self.reply(200,dict(cancel_requested=bool(job)));return
            self.reply(404,dict(error="Not found"))
        def do_GET(self):
            if self.path=="/health":self.reply(200,audit_assets());return
            if not self.path.startswith("/result/"):self.reply(404,dict(error="Not found"));return
            with jobs_lock:
                job=jobs.get(self.path.rsplit("/",1)[-1])
                value=None if job is None else {k:v for k,v in job.items() if k!="cancel"}
            self.reply(404 if value is None else 200,value or dict(error="Unknown job"))
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)

def serve(port=8790,cache_dir=None):
    server=make_server(port,cache_dir)
    try:server.serve_forever()
    finally:server.server_close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=8790);p.add_argument("--qwen-cache-dir")
    p.add_argument("--check",action="store_true",help="Read-only inventory; no service/model startup")
    p.add_argument("--hash-assets",action="store_true",help="Verify weight hashes during --check")
    args=p.parse_args()
    if args.check:print(json.dumps(audit_assets(args.hash_assets),ensure_ascii=False,indent=2))
    else:serve(args.port,args.qwen_cache_dir)
