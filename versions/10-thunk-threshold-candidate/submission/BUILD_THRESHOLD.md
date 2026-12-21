Fixed threshold candidate. Active native/engine.cpp and FP32 compatibility native/engine_reference.cpp use the same float32 logit threshold. No sigmoid is evaluated. Weights, topology, output shape/order and forward kernels are unchanged. Rebuild host engines using bash csrc/build_thunk.sh and bash csrc/build_reference.sh; see BUILD_FAST_NEXT.md for complete rebuild. Threshold selected on the repeatedly used public validation320, not hidden labels. Diagnostic SCAN_LOGIT_THRESHOLD is absent from this package. Original ZIP preserved.
{
  "probability_threshold": 0.47,
  "logit_threshold_float32": -0.1201443150639534,
  "comparison": "strict >",
  "selection": "highest global micro Dice on reused public validation320; not hidden test",
  "baseline": {
    "probability": 0.5,
    "logit": 0.0,
    "full": {
      "tp": 109027,
      "fp": 53010,
      "fn": 58812,
      "dice": 0.6610180795207896,
      "positive": 162037
    },
    "first160": {
      "tp": 51614,
      "fp": 24206,
      "fn": 29836,
      "dice": 0.6563743879951676,
      "positive": 75820
    },
    "last160": {
      "tp": 57413,
      "fp": 28804,
      "fn": 28976,
      "dice": 0.6652491802138976,
      "positive": 86217
    },
    "wall": 62.761859,
    "sha256": "8f77533fadd50ac9074be72797109ee1e4cfd7e5edcd9b10451884634fe42cc6"
  },
  "selected": {
    "probability": 0.47,
    "logit": -0.1201443150639534,
    "full": {
      "tp": 109821,
      "fp": 54561,
      "fn": 58018,
      "dice": 0.6611321981452105,
      "positive": 164382
    },
    "first160": {
      "tp": 52018,
      "fp": 24910,
      "fn": 29432,
      "dice": 0.6568841632044855,
      "positive": 76928
    },
    "last160": {
      "tp": 57803,
      "fp": 29651,
      "fn": 28586,
      "dice": 0.665002329688282,
      "positive": 87454
    },
    "wall": 51.037749,
    "sha256": "b70c4d7002012bb1f9db9877aac8b59714716a1b7e3112f874d6271e1276df99"
  },
  "original_archive_sha256": "9ae0488bb9a10ffa189f8b7d474570bf97584157dbe7575a88ad8abd3fd408c4",
  "weights_sha256": "0e2889ae09527067751931fc87941f7fe2624c4b800d85e385a32f090a1b0df9"
}