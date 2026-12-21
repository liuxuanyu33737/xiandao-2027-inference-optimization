"""HIP U-Net inference without a PyTorch dependency at run time."""
import ctypes as ct
from pathlib import Path

BATCH_SIZE = 32
FUSE_RELU = True


def main(input_path: str, output_path: str, device: str) -> None:
    import numpy as np

    kind, separator, index = device.partition(":")
    if kind != "cuda":
        raise ValueError(f"Expected a DCU device, got {device}")
    device_index = int(index) if separator else 0
    images = np.load(input_path, allow_pickle=False)
    if images.ndim != 3 or not len(images) or any(s < 8 or s % 8 for s in images.shape[1:]):
        raise ValueError("Expected nonempty NHW input with H/W divisible by eight")
    normalized = np.empty(images.shape, dtype=np.float32)
    for idx, image in enumerate(images):
        image = np.asarray(image, dtype=np.float64)
        if not np.isfinite(image).all():
            raise ValueError("Input must contain finite values")
        scale = image.std()
        normalized[idx] = (image - image.mean()) / scale if scale != 0 else 0
    masks = np.empty(images.shape, dtype=np.uint8)
    root = Path(__file__).resolve().parent
    weights = np.load(root / "weights" / "model.npz", allow_pickle=False)
    with weights as archive:
        packed = np.ascontiguousarray(archive["parameters"], dtype=np.float32)
    lib = ct.CDLL(str(root / "csrc" / "libunet.so"))
    run = lib.run_unet
    run.argtypes = [ct.c_void_p] * 3 + [ct.c_size_t] + [ct.c_int] * 6
    run.restype = ct.c_char_p
    error = run(normalized.ctypes.data, masks.ctypes.data, packed.ctypes.data,
                packed.size, *images.shape, device_index, BATCH_SIZE, int(FUSE_RELU))
    if error is not None:
        raise RuntimeError(error.decode("utf-8", errors="replace"))
    np.save(output_path, masks, allow_pickle=False)
