# Independent [SELF_ACCOUNT] training, inspired by authorized read-only [TEACHER_ACCOUNT] source
No peer weights or external data. Trained on official samples 0:1280 only.
Checkpoint selection: fixed threshold 0.50, samples 1280:1440; current-round audit
1440:1600. Both validation halves have been observed in earlier project rounds.
BN running statistics are computed from training data only and folded offline
into convolutions. Auxiliary heads are discarded. Inference performs no training,
compilation, BN adaptation, teacher inference or validation-label lookup.
For reproduction use Python3.11, PyTorch2.7.1 HIP6.3, NumPy1.26.4; put official
data/data.npy and data/label.npy in the project root. Run the supplied training
script from the public-data project root on a Slurm-allocated single DCU,4CPU;
it recreates all four arms with --output outputs/reproduce-learn570. The portable
copy omits our earlier-checkpoint baseline comparison. Export selected best.pt
with submission/weights/export.py. Rebuild offline
with bash submission/csrc/build.sh gfx936. The selected configuration is below.
{
  "name": "bn_dilate300",
  "epochs": 300,
  "augment": true,
  "focal": true,
  "aux": true,
  "dilation": 2,
  "refresh": true
}
This is a retained dilation=2 alternative. The predeclared calibration winner remains bn_full300.

Fine-tuning: first run the initial training recipe with --output outputs/slurm-1171593/learn570-training. Then run continue.py on an allocated DCU from the [SELF_ACCOUNT]/lxy project root with --output outputs/reproduce-finetune. Export the selected model checkpoint with export.py. See continuation-results.json.

Additional retained experiment fast. Inputs are NHW float32; z-score is per image using float64 statistics. Threshold0.50. All weights use official training images0:1280 only. Validation1280:1600 was seen in prior rounds.
Small checkpoint reproduction uses the existing initial training and continuation recipes, then review/reproduce_small.py --initial <continued best.pt> --output <folder> --method hflip_only --epochs60. Wide checkpoints use review/tricks_training.py --epochs300 --arms width24,width32 --output <folder> --seed20261216. Batch size and model averaging path are fixed in packaged sources/main.
Weights must be exported offline with submission/weights/export.py (small) or review/native_prepare.py export() (wide, including exact zero-channel padding24->32). Prepack those raw float weight binaries with review/pack16.py or review/pack32.py repack(raw,(16,32,64,128)); the packaged source expects this offline half matrix layout. Rebuild with bash submission/csrc/build.sh gfx936 in the DTK25.04.2 environment. For maximum, export and pack width24 as model0.bin and width32 as model1.bin.

Final deployed weights incorporate the offline combination and final-layer bias adjustment recorded in review/weight-average.json. The runtime comparator remains zero logits.

Final variant grid_blend. See fault_geometry/train.py and light.py for the training options, verify.py for the precise export and build. Training set 0:1280, calibration 1280:1440. Keep recipe.py on PYTHONPATH.

The CPU-only host_overlap.cpp starts input preparation while the HIP module loads. The same build.sh builds both libraries.

Current mirror/stream experiment. The selected runtime and weights are in mirror_stream/selection.json. To rebuild the libraries, run bash submission/csrc/build.sh gfx936 under the published DTK environment. 

Final variant uses an additional learned 3x3 linear classifier on the 16 final feature channels; see mirror_stream/readout.py, readout.pt, heads_native.py, and neighbor.py. The network trunk was frozen. Only official images 0:1280 were used to fit the readout. Training uses the supplied initial-folded.pt and recipe.py. Build with the packaged csrc/build.sh for gfx936. The 3x3 option was pursued after looking at the existing validation split.

Optional attention candidate: train the frozen base plus adapter with attention/fit.py on one DCU and official data/. The exported attention.pt corresponds to the calibration-selected seed and epoch in fit.json. Recreate csrc/attention_weights.inc with bench.coefficients(torch.load(checkpoint, map_location='cpu', weights_only=True)), then run bash submission/csrc/build.sh gfx936. Single head, 256 tokens, dimension 16, scale 0.25, noncausal. The native kernel uses tiled online softmax.

Early-exit candidate: run training/early_exit/exit_fit.py on one DCU with official data in data/. Only the auxiliary head and gate are fitted. The included exit.pt and selection.json define the fixed gate; csrc/exit_weights.inc and exit_config.inc contain the exported values. Rebuild using bash submission/csrc/build.sh gfx936. To export again, apply exit_bench.prepare to a clean attention baseline and then exit_bench.set_cut with the fixed threshold.

This structured-pruned submission uses light from training/pruning/selection.json. Run its listed training program from the official data project on one DCU. The packaged initial-folded.pt, attention and early-exit states are the teacher and pruning starting point. Convert the resulting checkpoint with training/pruning/export_weights.py CHECKPOINT submission/weights/model.bin. Use bash submission/csrc/build.sh gfx936 to rebuild the size-specialized native libraries.
