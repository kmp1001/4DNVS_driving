# Stage 9: evidence-conditioned generative 4D reconstruction (code snapshot, 2026-11-29)

Code only: no data, weights or caches. The files are copies from the working tree, grouped for review; they import each
other through the original directory layout (path constants at the top of the scripts), so this layout is not runnable as is.
The DGGT source and the nuScenes data are not included.

**Status**: data caches and the frozen vehicle representation are built; the latest flow-matching / training changes are
under pre-training checks. `00_IMPLEMENTATION_STAGE9.md` still describes the earlier version (changed since: distance-aware
teacher, unknown / padding handling, t = 0 samples, 48 x 48 x 4 m domain, vehicle Object Encoder, multi-GPU training).

| folder | content |
|---|---|
| `1_data` | geometry / ownership (`s9.py`), HD map (`scenario.py`), evidence banks and retrieval (`evidence.py`), multi-view teacher (`teacher.py`), samples (`dataset.py`), cache builds |
| `2_model_train` | joint hierarchical 3D DiT (`dit.py`), flow matching, losses and sampling (`flow.py`), training (`train_flow.py`), in-training evaluation (`quick_eval.py`), Slurm submission |
| `6_object_encoder` | vehicle point encoder + Gaussian decoder: data preparation, training, 12-vehicle evaluation |
| `3_dependencies` | earlier-stage modules imported by the above (file name prefix = original folder); `arcline_path_utils` is from nuScenes devkit 1.1.11 |
| `4_upstream_inputs` | scripts that produced the training inputs (feature cache, encoder / PCA, earlier object decoder) |
| `5_checks_eval` | functional checks, benchmarks, teacher comparison, evaluation |
