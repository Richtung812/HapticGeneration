# HapticGeneration

Generate action-specific haptic signals for pressing, tapping and sliding. This repository contains the model code, the natural-language interface, and the Windows source for Touch and piezoelectric feedback. Its input for training is the **processed signal dataset**.

This source-only release excludes all recordings, processed samples, weights, model caches, study prompts, normalization files, participant records, device profiles and experiment outputs. The Python model definitions are included. Use your own authorized data and local configuration. The hardware UI requires external protocol and calibration files even for some initialization paths.

## What runs without private assets

Use Python 3.10 or 3.11 in a virtual environment. Run commands from this directory. The CPU model test uses synthetic tensors for all three actions. It checks the semantic adapter, the material and low-frequency generator outputs, and codec reconstruction. It does not need checkpoints, a language model, a GPU or a haptic device.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
~~~

## Processed data

Put the processed dataset beside this directory or set the environment variable HAPTIC_DATA_ROOT to its absolute path. For example, in PowerShell use `$env:HAPTIC_DATA_ROOT = 'D:/Datasets/ProcessedData'`. No raw acquisition files are required. Supply the files locally.

~~~text
ProcessedData/
  captions/final_training_manifest_v5.csv
  vibration/
    press/  tap/  slide/
    preprocessing_metadata/normalization_stats_vibration_v2_train_only.json
  physics_semantics/material_physics_semantic_targets_v1.csv
  haptic_semantics/
  prompt_semantic_reasoner/
  experiment1_material_cv_35_5_10_final/
~~~

The loader resolves each target_signal_path relative to vibration. The fixed split has 2,066 training, 311 validation and 598 test events from 35, 5 and 10 distinct materials, respectively. Press, Tap and Slide have 100, 600 and 2,275 events. The five-fold material evaluation uses separate splits and per-fold training statistics.

~~~sh
python -m tools.check_data
python -m tools.check_data --full
~~~

The full check loads all 2,975 samples and validates shapes, masks and numerical values. See src_clean/data/dataset.py for the input contract.

## Training stages

Inspect the planned inputs and destinations first. Remove --plan to run one stage. The wrapper refuses to reuse existing output directories. Use this wrapper because the original research scripts include overwrite options.

~~~sh
python -m tools.train codec --plan
python -m tools.train generator --plan
python -m tools.train adapter --plan
~~~

1. **Codec** trains the Shared-High model with two private blocks and up to 200 epochs. The selected checkpoint is written beneath workspace/runs/experiment3_shared_high_final/.
2. **Generator** exports training and validation latents to a new latents_shared_high_final200 folder in the processed data directory, then trains the two generation stages with seed 2028. This step needs a writable dataset copy and the codec checkpoint.
3. **Adapter** requires the stage-two checkpoint and two additional files in ProcessedData/qwen_direct_v3_train_cache/. They are qwen_direct_v3_train_semantics.npz and qwen_direct_v3_train_cache_summary.json. These are separate research assets. The original cache builder also checks the completed Qwen audit, the frozen v2 study and the source prompt table. The processed signals alone cannot reproduce this stage.

These launchers cover base training. Reproducing the final language-conditioned results additionally requires the frozen friction-grounding runs and study-specific assets. The evaluation and training modules include historical dependencies loaded by the frozen pipeline. Their presence does not imply that each method runs during inference.

## Frozen text inference

The entry point is src_clean/pipelines/train_final_slide_friction_grounding.py. It validates the original code and asset hashes. Preserve line endings for these files. The optional language stack in requirements-language.txt requires compatible PyTorch, CUDA and AWQ packages. Use a separate environment for language inference.

The source archive omits the Qwen3-14B-AWQ model, trained checkpoints, adapter decision and normalization assets. Restore the original compatible bundle under workspace/runs. The following audit lists the exact expected paths and returns a nonzero exit code if files are missing or differ. The optional flag stages only a verified copy of the training statistics at the fixed workspace/data path required by the original audit.

~~~sh
python -m tools.check_frozen --stage-normalization
python -m tools.check_frozen
~~~

Use HF_HOME for the model cache or HAPTIC_MODEL_DIRS for optional additional search directories (separate them with the platform path separator). This portable lookup changes the parser source hash. Historical hardware manifests pinned to the original parser require their matching original deployment.

After provisioning the private assets and the local Qwen model, choose a new output directory for each call.

~~~sh
python -m src_clean.pipelines.train_final_slide_friction_grounding --prompt "Press a firm surface" --qwen-model assets/model/Qwen3-14B-AWQ --output workspace/runs/example_press
~~~

This command generates signals offline. It does not start the device interface. The inventory check covers ten local assets. The inference entry performs additional checks including the language model.

## Hardware source

- hardware/01_HapticLab_Qt_App contains main.py, the read-only monitor backend, piezo output, and the E1 and E2 study interfaces.
- hardware/02_Touch_Cpp_Diagnostics contains the separate C++ diagnostics and bridge client.
- hardware/haptic_models_local_e1 contains an isolated deployment worker and the source files named in its integrity manifest. Its fold-specific bundle is separate from the main training workspace.

Use a separate Windows environment with the Qt application's requirements.txt. The native targets require CMake, a C++17 toolchain and the OpenHaptics SDK. Supply OH_SDK_BASE explicitly, including for signed subprojects that retain a historical default. For example, configure the read-only monitor from PowerShell with an installed SDK.

~~~powershell
cmake -S hardware/01_HapticLab_Qt_App -B build/monitor -A x64 "-DOH_SDK_BASE=$env:OH_SDK_BASE"
cmake --build build/monitor --config Release
~~~

Device operation and formal study sessions require separate calibration, local settings, study bundles, drivers and native binaries. These materials and participant records are excluded. The CPU tests do not validate device operation.

## Additional comparison methods

Run `python Chapter4_Recent_Baselines/macro.py` from the repository root for the adapted Heravi-DFT, AR and HNF comparisons. This runs training and evaluation across five material folds. The methods share a mechanical predictor and use distinct vibration models. The evaluation conditions include measured response descriptors. AR is applied to tapping as well as sliding. HNF uses a projection of the conditioning vector in place of image features.

Set `PAPER_ROOT` to an external experiment directory with the following layout. This script reads this directory independently of HAPTIC_DATA_ROOT. Replace F with 1 through 5 and SPLIT with train, val or test.

```text
workspace/data/vibration/
workspace/data/experiment1_material_cv_35_5_10_final/fold_F/manifest.csv
workspace/data/experiment1_material_cv_35_5_10_final/fold_F/preprocessing/normalization/normalization_stats_vibration_v2_train_only.json
workspace/runs/experiment1_material_cv_35_5_10_final/fold_F/semantics/SPLIT_haptic_semantic_manifest_v1.csv
```

Local checkpoints and metrics are written to Chapter4_Recent_Baselines/Macro/. Do not publish this directory. Use only trusted checkpoints.

The HNF field implementation is adapted from [Haptic Neural Fields](https://github.com/mmlab-cv/HapticNeuralFields). See [its MIT license](Chapter4_Recent_Baselines/HNF_LICENSE). See also [Heravi et al.](https://doi.org/10.1109/TOH.2024.3382258) and [Qian et al.](https://doi.org/10.1109/HAPTICS66823.2026.11495499).
