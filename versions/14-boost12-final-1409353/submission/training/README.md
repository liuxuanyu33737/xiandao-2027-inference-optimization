# Reproducing the 15 by 3 student

The supplied phase_init.pt is the EMA training state of the earlier 3 by 3 student trained on the same public split. The middle three rows of the new filter inherit the previous weights. All other rows start at zero. The first-layer tap pairs are embedded in both fast_edges.hip files. The remaining layers use weights/model.bin and generated kernel constants. The threshold was fixed using the 320-image development split. Use optimum() for recalibration of a different checkpoint. The packaged threshold is specific to the included student.

For regeneration of binaries and weights from the packaged checkpoint, run in the public project directory, with the official Python DCU environment and compiler/gcc/12.2.0 plus compiler/dtk/25.04.2.

    python submission/training/reproduce.py export restored/submission

For training, use one allocated DCU, four CPU threads and the official public data/data.npy and data/label.npy. PRIVATE is the authorized training directory containing mentor12_clean.zip and the four teacher checkpoints in teacher_recipe.json. They are used offline only. The teacher is a shared model from [TEACHER_ACCOUNT]. Its weights and private definition archive are not redistributed in this submission.

    python submission/training/reproduce.py teach "$PRIVATE"
    python submission/training/reproduce.py train "$PRIVATE"
    python submission/training/reproduce.py export retrained/submission boost12_reproduction/hidden.pt

The public split is recorded in split.json. Only the training portion is used for gradient updates. The first 160 validation images are used for checkpoint selection. Training can differ slightly across devices and software versions. The current student was selected after repeated public development experiments. No hidden score has been observed.
