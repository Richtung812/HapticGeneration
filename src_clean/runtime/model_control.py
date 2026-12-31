"""Model NPZ -> reviewed-range controller descriptor. Never accesses devices."""
import hashlib
import json
import math
from pathlib import Path
import zipfile
import numpy as np
CHANNELS=["normal_force","tangential_force","indentation","acceleration_x","acceleration_y","acceleration_z"]
ATTRIBUTES=["hardness","friction","rebound","deformation","roughness","grain","texture_scale_proxy","spectral_regularity_proxy"]
SEMANTICS=["firmness","springiness","impact_strength","impact_vibration","impact_frequency","impact_sustain",
           "friction","sliding_vibration","sliding_frequency","friction_variability"]
HASH_KEYS=["source_sha256","pipeline_sha256","action_router_sha256","qwen_model_source_sha256",
           "adapter_sha256","generator_sha256","latent_normalization_sha256","codec_sha256","signal_normalization_sha256"]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_model_plan(path):
    path=Path(path).resolve()
    if path.stat().st_size>8*1024*1024:raise ValueError("NPZ too large")
    with zipfile.ZipFile(path) as zipped:
        if sum(x.file_size for x in zipped.infolist())>32*1024*1024:raise ValueError("Expanded NPZ too large")
    digest=sha(path)
    with np.load(path,allow_pickle=False) as z:
        scalar=lambda key:z[key].item()
        if scalar("format_version") not in ("qwen_direct_prompt","qwen_direct_v3_prompt_only_v1"):
            raise ValueError("Not the frozen free-Prompt NPZ contract")
        action=str(scalar("action"))
        if action not in ("press","tap","slide") or scalar("status")!="ok":raise ValueError("No unambiguous generated action")
        if scalar("signal_space")!="normalized_model_space_not_hardware_command":raise ValueError("Unknown signal space")
        if int(scalar("sample_rate_hz"))!=10000 or z["channel_names"].tolist()!=CHANNELS:raise ValueError("Signal contract mismatch")
        expected_length={"press":4096,"tap":3000,"slide":5000}[action]
        expected_channels={"press":[0,2],"tap":[0,3,4,5],"slide":[0,1,3,4,5]}[action]
        signal=np.asarray(z["signal"],dtype=float)
        if signal.shape!=(expected_length,6) or not np.isfinite(signal).all():raise ValueError("Unexpected action-specific six-channel shape")
        if z["valid_channels"].tolist()!=expected_channels:raise ValueError("Action channel mask mismatch")
        inactive=[i for i in range(6) if i not in expected_channels]
        if inactive and np.max(np.abs(signal[:,inactive]))>1e-5:raise ValueError("Inactive action channels are not masked")
        if z["generator_semantic_names"].tolist()!=SEMANTICS or z["attribute_names"].tolist()!=ATTRIBUTES:
            raise ValueError("Semantic order mismatch")
        semantic=np.asarray(z["generator_semantic"],dtype=float)
        levels=np.asarray(z["attribute_levels"]);mask=np.asarray(z["attribute_mask"],dtype=float)
        if semantic.shape!=(10,) or not np.isfinite(semantic).all() or levels.shape!=(8,) or mask.shape!=(8,):
            raise ValueError("Invalid semantic data")
        if not np.isfinite(mask).all() or np.any((mask!=0)&(mask!=1)) or not np.isin(levels,[-1,0,1,2]).all():
            raise ValueError("Invalid attribute mask/levels")
        if np.any((mask==1)&(levels<0)):raise ValueError("Specified attribute has no level")
        hashes={}
        for name in HASH_KEYS:
            value=str(scalar(name))
            if len(value)!=64 or any(c not in "0123456789abcdef" for c in value):raise ValueError("Invalid provenance: "+name)
            hashes[name]=value
        prompt=str(scalar("prompt"));seed=int(scalar("generator_seed"))
        valid=int(scalar("valid_length_samples"))
        expected={"press":4096,"tap":3000,"slide":5000}[action]
        if valid!=expected:raise ValueError("Unexpected action length")
    if sha(path)!=digest:raise RuntimeError("Input changed during mapping")
    # A bounded monotone coordinate transform, not a physical calibration or new learned generator.
    u=(np.tanh(semantic)+1)/2
    controller=dict(stiffness_N_per_mm=float(.08+.12*u[0]),normal_damping_Ns_per_mm=.001,
        friction_mu=float(.05+.45*u[6]),viscous_Ns_per_mm=.0005,
        texture_amplitude_N=float(.002+.015*u[7]),texture_period_mm=float(2.6-1.3*u[8]))
    acceleration=signal[:valid,5]-signal[:valid,5].mean()
    rms=float(np.sqrt(np.mean(acceleration**2)))
    blocks=np.array_split(acceleration,32)
    envelope=[float(np.sqrt(np.mean(b*b))) for b in blocks]
    spectrum=np.abs(np.fft.rfft(acceleration))**2
    frequency=np.fft.rfftfreq(valid,1/10000)
    if not math.isfinite(rms) or not np.isfinite(spectrum).all():raise ValueError("Signal descriptor overflow")
    centroid=float((frequency*spectrum).sum()/spectrum.sum()) if spectrum.sum()>1e-16 else 0
    normalization_path=Path(__file__).resolve().parents[2]/"workspace/data/vibration/preprocessing_metadata/normalization_stats_vibration_v2_train_only.json"
    normalization_info=dict(expected_sha256=hashes["signal_normalization_sha256"],local_file_verified=False)
    if normalization_path.is_file() and sha(normalization_path)==hashes["signal_normalization_sha256"]:
        stats=json.loads(normalization_path.read_text(encoding="utf-8"))
        normalization_info.update(local_file_verified=True,path=str(normalization_path),metadata=stats)
    attr=[dict(name=n,level=int(l),specified=bool(m)) for n,l,m in zip(ATTRIBUTES,levels,mask)]
    plan=dict(contract="model_slide_device_conditions_v1",source_kind="frozen_model_npz",
        input_path=str(path),input_sha256=digest,mapping_source_sha256=sha(__file__),prompt=prompt,action=action,generator_seed=seed,
        embedded_fingerprints=hashes,fingerprints_rechecked_against_weights=False,attributes=attr,
        generator_semantic_names=SEMANTICS,generator_semantic=semantic.tolist(),signal_space="normalized_model_space_not_hardware_command",
        physical_mapping_calibrated=False,hardware_output_authorized=False,
        normalization_sha256=hashes["signal_normalization_sha256"],normalization_information=normalization_info,
        controller=controller if action=="slide" else None,live_supported=action=="slide",
        piezo=dict(ac_rms_model_units=rms,envelope_rms_model_units=envelope,
            reference_rms=.03819474163563993,reference_speed_mm_s=20.0,
            spatial_profile_length_mm=valid/10000*20.0,frequency_byte=32,amplitude_cap=32,
            nominal_carrier_hz=250,physical_frequency_verified=False,spectral_centroid_hz=centroid,
            mapping="AC-RMS spatial descriptor -> amplitude byte; fixed previously used carrier",
            waveform_fidelity_claim=False,firmware_watchdog_verified=False),
        preview_model_units=signal[np.linspace(0,valid-1,180).astype(int)].T.tolist(),
        mapping_note="Uncalibrated deployment proxy using real Adapter conditions and generated acceleration; not six-channel playback")
    if action=="slide":
        from .waveform_renderer import descriptor
        plan["waveform_descriptor"]=descriptor(signal)
        plan["render_policy"]="model_waveform_v1"
    return plan
def device_test_plan():
    return dict(contract="model_slide_device_conditions_v1",source_kind="device_test",action="slide",
        prompt="",input_sha256="device-test",physical_mapping_calibrated=False,hardware_output_authorized=False,
        live_supported=True,controller=dict(stiffness_N_per_mm=.15,normal_damping_Ns_per_mm=.001,
        friction_mu=.25,viscous_Ns_per_mm=.0005,texture_amplitude_N=.008,texture_period_mm=2),
        piezo=dict(ac_rms_model_units=.03819474163563993,envelope_rms_model_units=[.03819474163563993]*32,
        reference_rms=.03819474163563993,reference_speed_mm_s=20,spatial_profile_length_mm=10,
        frequency_byte=32,amplitude_cap=32,physical_frequency_verified=False,waveform_fidelity_claim=False))
