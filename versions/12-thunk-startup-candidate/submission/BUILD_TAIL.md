Tail optimization candidate, fixed main(input_path, output_path, device).
Normal path: CPU input preparation thread also creates and prefaults the per-call
anonymous shared mask buffer while the allocated GPU is initialized. The engine
registers this same buffer for the one allocated GPU and copies final uint8 masks
directly into it. If registration/mapping is unsupported, the original ordinary
host staging and memcpy path is used. No predictions are cached across calls.
The output preparation struct appends fields; compatibility accessors retain ABI.
MaskOutput borrows the CPU preparation mapping, which remains alive until GPU
unregistration and all worker user-space cleanup finish. Parent retains its own
mapping and waits for all complete O_DIRECT writes before closing the output.
No output-thread/packaged-task is needed for a 24-byte IPC notification after each
completed GPU batch. Finish notification precedes actual resource cleanup, but
parent success still requires the separate cleanup ACK and mandatory waitpid at
Python exit. GPU cleanup/normal process exit is fully included in measured time.
Output workers use separate work/completion condition variables and stop while
the final I/O drains; all threads are joined before main returns.
Weights, GPU machine code, batch100, threshold0.47, tensor arithmetic, input and
output coordinate order are unchanged. One allocated GPU and allocated4CPU only.
Rebuild host changes: bash csrc/build_thunk.sh; bash csrc/build_reference.sh.
See BUILD_FAST_NEXT.md for complete GPU+host reconstruction. Original packages
are preserved. This is not an official competition submission or a 40ms claim.
