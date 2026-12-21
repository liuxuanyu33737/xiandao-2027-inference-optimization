# Reproducing the 15 by 3 student

The supplied phase_init.pt is the EMA training state of the earlier 3 by 3 student trained on the same public split. The middle three rows of the new filter inherit the previous weights. All other rows start at zero. The first-layer tap pairs are embedded in both fast_edges.hip files. The remaining layers use weights/model.bin and generated kernel constants. The threshold was fixed using the 320-image development split. Use optimum() for recalibration of a different checkpoint. The packaged threshold is specific to the included student.

For regeneration of binaries and weights from the packaged checkpoint, run in the public project directory, with the official Python DCU environment and compiler/gcc/12.2.0 plus compiler/dtk/25.04.2.

    python submission/training/reproduce.py export restored/submission

For training, use one allocated DCU, four CPU threads and the official public data/data.npy and data/label.npy. PRIVATE is the authorized training directory containing mentor12_clean.zip and the four teacher checkpoints in teacher_recipe.json. They are used offline only. The teacher is a shared model from [TEACHER_ACCOUNT]. Its weights and private definition archive are not redistributed in this submission.

    python submission/training/reproduce.py teach "$PRIVATE"
    python submission/training/reproduce.py train "$PRIVATE"
    python submission/training/reproduce.py export retrained/submission boost12_reproduction/cw.pt

The public split is recorded in split.json. Only the training portion is used for gradient updates. The first 160 validation images are used for checkpoint selection. Training can differ slightly across devices and software versions. The current student was selected after repeated public development experiments. No hidden score has been observed.

## Additional student training

After the 15 by 3 hidden-feature checkpoint, paired original and flipped views are trained for 50 epochs. The best checkpoint on the first 160 development images is retained. The secondary view, training losses and teacher do not run at inference. The steps above use reproduce.py as the entry point. Its export operation with the included student.pt rebuilds the exact candidate without the teacher. For a newly trained checkpoint, recalibrate the threshold on public development data before deployment.

The selected continuation is control. Additional training follows the mirror checkpoint with a fixed seed.

Final refinement uses cw for 25 training epochs. The deployed network processes one view. The teacher is not needed to export the bundled checkpoint.

> Repository archive note (2026-12-21): private identifiers and local/cluster paths have been replaced with bracket placeholders. The teammate-provided K136 teacher weights and recipe are intentionally not distributed; this package only runs the single 169,010-parameter student. See `../../../docs/attribution.md`.
