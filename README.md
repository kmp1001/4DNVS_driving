# Stage 9: evidence-conditioned generative 4D reconstruction (code snapshot, 2026-11-29)

Code only: no data, weights or caches. The files are copies from the working tree, grouped for review; they import each
other through the original directory layout (path constants at the top of the scripts), so this layout is not runnable as is.
The DGGT source and the nuScenes data are not included.

**Status** (2026-11-29, final): the two-stage pipeline (stage 1 Surface Support Completion, stage 2 Sparse Feature
Diffusion) was trained to 5000 steps on 32 training scenes and evaluated on all 37 chunks of the 8 validation scenes.
**The results are negative**: the whole pipeline is level with evidence-only fusion B overall (LPIPS 0.584 vs 0.588),
current-visible regions are clearly worse, and newly generated regions are grey-white noise. A final localisation
experiment shows the bottleneck is the generated latent, not the predicted support: on the teacher support the generated
features give 0.619 LPIPS on newly covered pixels against 0.492 with teacher latents. Training is paused (nothing was
resumed to 20000 steps). Reports: `7_results/REPORT_PIPE_FINAL.md`, `REPORT_PIPE_5000.md`, `REPORT_PIPE.md`,
`REPORT_V2_LOC.md`, `REPORT_V2.md` (earlier V2 completion model, acceptance failed).

Pipeline files: `1_data/{geo,geo_sweeps}.py`, `2_model_train/{sparse_dit,pipeline,train_pipeline}.py` with the Slurm
scripts, `5_checks_eval/{eval_pipeline,eval_summary,eval_final,eval_final_summary}.py`. The flow-matching formulas follow
microsoft/TRELLIS (MIT). Older diagnostics (`diag_v2.py`, `diag_gen.py`, `diag_e.py`, `checks.py`, `geo_labels*.py`) need
the earlier versions of the modules they import (see the git history).

| folder | content |
|---|---|
| `1_data` | geometry / ownership (`s9.py`), HD map (`scenario.py`), evidence banks and retrieval (`evidence.py`), multi-view teacher (`teacher.py`), samples (`dataset.py`), cache builds |
| `2_model_train` | joint hierarchical 3D DiT (`dit.py`), flow matching, losses and sampling (`flow.py`), training (`train_flow.py`), in-training evaluation (`quick_eval.py`), Slurm submission |
| `6_object_encoder` | vehicle point encoder + Gaussian decoder: data preparation, training, 12-vehicle evaluation |
| `3_dependencies` | earlier-stage modules imported by the above (file name prefix = original folder); `arcline_path_utils` is from nuScenes devkit 1.1.11 |
| `4_upstream_inputs` | scripts that produced the training inputs (feature cache, encoder / PCA, earlier object decoder) |
| `5_checks_eval` | functional checks, benchmarks, teacher comparison, evaluation |
| `7_results` | reports and metric JSON files (no images, data or weights) |
