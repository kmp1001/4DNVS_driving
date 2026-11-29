# Stage 9: evidence-conditioned generative 4D reconstruction (code snapshot, 2026-11-29)

Code only: no data, weights or caches. The files are copies from the working tree, grouped for review; they import each
other through the original directory layout (path constants at the top of the scripts), so this layout is not runnable as is.
The DGGT source and the nuScenes data are not included.

**Status** (2026-11-29, V2): Evidence-preserving Scene Completion was implemented and trained once (4 overfit samples,
3000 steps, 2 GPUs, warm start from the formal step-1000 weights). **The acceptance test failed**: overall LPIPS 0.525
against 0.523 for evidence-only fusion B, current-visible LPIPS worse (0.483 vs 0.438), 4.24x the teacher's Gaussian count,
vehicles worse; never-observed regions improved (0.541 vs 0.568). No formal 10k training was started. Reports:
`7_results/REPORT_V2_STAGE1.md` (training-free diagnosis) and `7_results/REPORT_V2.md`; metrics in `7_results/v2_*`.

The code in this tree is V2. V2 files: `1_data/{dataset,evidence}.py`, `2_model_train/{flow,train_flow,quick_eval}.py`,
`2_model_train/train_v2.sbatch` (run configuration: `7_results/v2_overfit/config.json`),
`5_checks_eval/{evaluate,checks_v2,v2_tables,eval_v2_extra,diag_v2,diag_v2_tables}.py`. `diag_v2.py` (stage 1) ran against
the pre-V2 model code, and it, `diag_gen.py`, `diag_e.py` and `checks.py` need the pre-V2 versions (commit `dcab367`) of
the modules they import. `00_IMPLEMENTATION_STAGE9.md` describes the first (pre-V2) version; formal training of that version
was stopped at step 1000, and its E1-E3 diagnostics are in `7_results/REPORT_E.md`.

| folder | content |
|---|---|
| `1_data` | geometry / ownership (`s9.py`), HD map (`scenario.py`), evidence banks and retrieval (`evidence.py`), multi-view teacher (`teacher.py`), samples (`dataset.py`), cache builds |
| `2_model_train` | joint hierarchical 3D DiT (`dit.py`), flow matching, losses and sampling (`flow.py`), training (`train_flow.py`), in-training evaluation (`quick_eval.py`), Slurm submission |
| `6_object_encoder` | vehicle point encoder + Gaussian decoder: data preparation, training, 12-vehicle evaluation |
| `3_dependencies` | earlier-stage modules imported by the above (file name prefix = original folder); `arcline_path_utils` is from nuScenes devkit 1.1.11 |
| `4_upstream_inputs` | scripts that produced the training inputs (feature cache, encoder / PCA, earlier object decoder) |
| `5_checks_eval` | functional checks, benchmarks, teacher comparison, evaluation |
| `7_results` | reports and metric JSON files (no images, data or weights) |
