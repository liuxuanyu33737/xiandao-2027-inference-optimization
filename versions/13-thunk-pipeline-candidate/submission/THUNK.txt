# Experimental faster inference, target not yet achieved

Fixed interface: submission/main.py, main(input_path,output_path,device).
Architecture and learned parameters are retained. Changes: FP16 intermediate
features with FP32 accumulation; wider 64-column MMAC tiles at spatial64/128;
fixed-shape pooling; two-stage 1x1 projection plus spatial-gather output head;
the output-head projection uses FP16 weights and FP16 storage (rounding differs);
provided GCC12 C++ library statically linked privately into our own engine;
bounded CPU output-write threads and pre-sized NPY output; read-only input mmap
registered for the allocated GPU, falling back to ordinary staging when this
registration or mapping is unsupported. No input file is modified.

Batch100, one allocated GPU, allocated4CPU, IO threads8 (at most four data-write
jobs for400 images). Every call is fresh; no GPU context/result cache survives
the complete process. GPU helper acknowledges completed inference and SDK/CPU
cleanup before main returns. Output data and all writes finish before main
returns. A required C Py_AtExit callback waits for normal helper process exit
before the measured parent ends. Late failure yields nonzero parent exit.
No interpreter launch flags, core platform libraries, driver, device masks,
evaluation code, hidden labels or external models are changed.

Rebuild in the published GCC12.2.0/DTK25.04.2 environment, from this directory:
    bash csrc/build_gpu_transfer.sh
    bash csrc/build_model_features.sh
    bash csrc/build_head_project.sh
    bash csrc/build_reference_gpu.sh
    bash csrc/build_thunk.sh
    bash csrc/build_reference.sh
    bash csrc/build_worker.sh

Active sources are model_features.hip, conv_mmac.hip, fast_edges.hip,
attention.hip, head_project.hip, native/engine.cpp, prepare_light.c,
overlap_entry.c, output_pool.h, overlap_worker.c and the manifest generators.
reference_gpu holds independently buildable FP32 compatibility GPU sources.
The older unet_np.hip/build.sh path is historical, not the active build path.
All weights/constants and head_projection.json are fixed to this checkpoint;
changing checkpoints requires regenerating the embedded trained constants.

The FP32 compatibility engine is selected only by actual driver/topology
capability failure. It uses the same learned weights and CPU normalization;
floating-point results may differ slightly from the FP16 normal path.
Only one visible allocated GPU is accepted before allocation. Unsupported
read-only input registration uses an ordinary in-process staging copy, without
restarting inference or reopening the output protocol.

Validation is public320, repeatedly used during development, not hidden-set
accuracy. This is an independent candidate; retained original ZIP is unchanged.
40ms is the target, not a claimed result or an official competition submission.
