"""Batch 32 FP32 inference using the project reference HIP convolution."""
import ctypes
import random
from pathlib import Path

BATCH_SIZE = 32
SEED = 12345

def make_convolution(torch, device):
    library = ctypes.CDLL(str(Path(__file__).parent / "csrc" / "libconv2d.so"))
    launch = library.launch_conv2d_hip
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 9 + [ctypes.c_size_t]
    launch.restype = ctypes.c_int
    stream = torch.cuda.current_stream(device).cuda_stream

    def convolve(x, weight, bias, stride, padding, dilation, groups):
        if x.dtype != torch.float32 or groups != 1 or stride != (1, 1) or dilation != (1, 1):
            raise ValueError("Expected FP32 convolution with stride 1, dilation 1 and one group")
        x = x.contiguous()
        n, in_channels, height, width = x.shape
        out_channels, _, kh, kw = weight.shape
        ph, pw = padding
        out = x.new_empty((n, out_channels, height + 2 * ph - kh + 1, width + 2 * pw - kw + 1))
        error = launch(x.data_ptr(), weight.data_ptr(), bias.data_ptr() if bias is not None else None,
                       out.data_ptr(), in_channels, height, width, out_channels, kh, kw, ph, pw,
                       out.numel(), stream)
        if error:
            raise RuntimeError(f"HIP convolution launch failed: {error}")
        return out

    return convolve

def main(input_path: str, output_path: str, device: str) -> None:
    import numpy as np
    import torch
    from data import normalize_image
    from model import UNet
    from ops import BACKENDS

    images = np.load(input_path, allow_pickle=False)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(device)
    model = UNet(backend="torch")
    weights = Path(__file__).parent / "weights" / "model.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    model = model.to(device).eval()
    masks = np.empty(images.shape, dtype=np.uint8)
    baseline_conv = BACKENDS["torch"]
    if device.type == "cuda":
        BACKENDS["torch"] = make_convolution(torch, device)
    try:
        with torch.inference_mode():
            for offset in range(0, len(images), BATCH_SIZE):
                batch = images[offset:offset + BATCH_SIZE]
                x = np.stack([normalize_image(image) for image in batch])[:, None]
                probabilities = model(torch.from_numpy(x).to(device)).sigmoid()
                masks[offset:offset + len(batch)] = (
                    (probabilities[:, 0] > 0.5).to("cpu", dtype=torch.uint8).numpy()
                )
        np.save(output_path, masks, allow_pickle=False)
    finally:
        BACKENDS["torch"] = baseline_conv
