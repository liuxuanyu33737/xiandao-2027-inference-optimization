Startup candidate, fixed submission/main.py and main(input_path, output_path, device).
Build host changes: bash csrc/build_thunk.sh; bash csrc/build_reference.sh.
build_worker.sh links our own prepare_light.c into infer_worker with exported
prep_* API symbols. Normal libhsa_engine.so no longer DT_NEEDEDs libprepare_cpu;
libprepare_cpu.so is still rebuilt/provided for the FP32 compatibility engine.
The static C preparation and compatibility DSO are built from the same source.
CPU preparation also reads the three fixed .hsaco files into per-call buffers;
their bytes, size validation, kernel descriptors and GPU allocation path do not
change. Buffers are freed on cleanup. No code or result survives a process.
If preparation has completed by device initialization, no extra future/waiting
threads are created. If pending, preserve original asynchronous waiting/output
preparation to overlap slow I/O with queue setup. Readiness changes scheduling
only: one fixed model, threshold0.47, batch100 and GPU math path for every input.
After the input copy is complete, start the unchanged GPU normalization kernel
before unregistering the now-unused CPU input mapping; wait for normalization
before reading its validity flag or launching inference. No GPU source pages
are unregistered until their copy completion is observed.
All output writes, CPU/GPU cleanup and mandatory native child exit wait remain.
See BUILD_TAIL.md and BUILD_FAST_NEXT.md for prior changes and full GPU rebuild.
No new device masks, memory policy, runtime replacement, launch flags, persistent
processes or prediction caches. Queue-alignment/populate experiments not used.
