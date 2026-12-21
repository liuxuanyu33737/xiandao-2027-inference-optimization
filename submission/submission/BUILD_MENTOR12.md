# Long trace student
One 169010-parameter student trained on 1280 public images, with training-only distillation from the K136 four-model teacher shared by [TEACHER_ACCOUNT]. The new 15 by 3 input layer uses embedded coefficients in both fast_edges.hip files. See training/README.md for the offline recipe and source of training weights. No teacher, ensemble, test-time augmentation, or input-dependent thresholds are used at inference. The decision uses a strict FP32 comparison with the logit in THRESHOLD.json.

Use Python 3.11 on the competition image and load compiler/gcc/12.2.0 and compiler/dtk/25.04.2. The compiled target is gfx936. With the supplied weights and generated constant arrays in the source tree, rebuild from the submission directory in this order.

    bash csrc/build_gpu_transfer.sh
    bash csrc/build_model_features.sh
    bash csrc/build_head_project.sh
    bash csrc/build_thunk.sh
    bash csrc/build_reference_gpu.sh
    bash csrc/build_reference.sh

Call submission.main.main(input_path, output_path, "cuda:0") in a fresh interpreter. Both input and output use 128 by 128 NHW NumPy arrays, float32 in and uint8 out. The primary path uses up to 96 samples initially and up to 96 thereafter. The separate reference path retains its original batching. All output writes, cleanup and child process collection finish by Python process exit. The public validation split and training audit are retained separately in the experiment directory.

## Inference changes, 2026-12-12

The first encoder block produces its skip tensor and pooled tensor in one dispatch. The pooled tensor uses offset 16 planes, clear of the input and output of the convolution. The last decoder block applies the head projection in local shared memory, after the original FP16 rounding. The attention kernel computes two query rows per thread group lane with the same reduction order. No channel, checkpoint, threshold, dataset or device selection changes were made.

Intermediate output writes stop at aligned boundaries. The next write carries any remaining bytes. The final write covers all remaining masks.

## 2026-12-13

The main kernels group adjacent features in fours. Intermediate pool outputs are generated in the same launch as the associated convolution. CPU input retirement runs alongside the forward pass, after the uploaded data is no longer used, with explicit completion before device cleanup. All output files and the worker's final exit are included in measurement. The threshold in both paths is specific to the bundled student.

After validating the input shape and file size, a new output file may be prepared in parallel. Existing destinations follow the original handling.

## Final build

Student cw, host variant w16c16_scope. The optimization is inside each invocation. All masks are written to disk and both processes exit normally. Rebuild with training/reproduce.py export as described in the training README.

> Repository archive note (2026-12-21): private identifiers and local/cluster paths have been replaced with bracket placeholders. The teammate-provided K136 teacher weights and recipe are intentionally not distributed; this package only runs the single 169,010-parameter student. See `../../docs/attribution.md`.
