"""Optionally prepack only the layers routed through the matrix kernel."""
import argparse
from pathlib import Path
import struct


def repack(raw, scopes):
    channels_in = (1, 32, 32, 64, 64, 128, 128, 256, 384, 128, 192, 64, 96, 32, 32)
    channels_out = (32, 32, 64, 64, 128, 128, 256, 256, 128, 128, 64, 64, 32, 32, 1)
    sides = (128, 128, 64, 64, 32, 32, 16, 16, 32, 32, 64, 64, 128, 128, 128)
    result = bytearray(raw)
    offset = 0
    for li, (ci, co, side) in enumerate(zip(channels_in, channels_out, sides)):
        taps = 1 if li == 14 else 9
        count = ci * co * taps
        if ci % 16 == 0 and co % 16 == 0 and side in scopes:
            src = struct.unpack_from(f"<{count}f", raw, offset)
            packed = bytearray(count * 4)
            dest = 0
            for oi in range(0, co, 16):
                for ii in range(0, ci, 16):
                    for tap in range(9):
                        for lane in range(64):
                            base = ((oi + lane % 16) * ci + ii + 4 * (lane // 16)) * 9 + tap
                            struct.pack_into("<4e", packed, dest, *(src[base + k * 9] for k in range(4)))
                            dest += 8
            if dest != 2 * count:
                raise RuntimeError("Invalid matrix tile size")
            result[offset:offset + 4 * count] = packed
        offset += (count + co) * 4
    if offset != len(raw):
        raise ValueError("Unexpected size for the width-16 U-Net checkpoint")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csrc", type=Path)
    args = parser.parse_args()
    csrc = args.csrc.resolve()
    unet = csrc / "unet_np.hip"
    entry = csrc.parent / "main.py"
    target = csrc.parent / "weights/model_mmac.bin"
    source = unet.read_text(encoding="utf-8")
    py = entry.read_text(encoding="utf-8")
    include = '#include "conv_mmac.hip"'
    if source.count(include) != 1 or target.exists() or py.count("weights/model.bin") != 1:
        raise SystemExit("Expected a fresh prepared matrix candidate with the original model path")
    sides = {side for side in (16, 32, 64, 128) if f"speed08_mmac::launch<{side}," in source}
    if not sides:
        raise SystemExit("Candidate has no matrix layers")
    target.write_bytes(repack(target.with_name("model.bin").read_bytes(), sides))
    entry.write_text(py.replace("weights/model.bin", "weights/model_mmac.bin"), encoding="utf-8")
    unet.write_text(source.replace(include, "#define SPEED08_MMAC_PACKED\n" + include), encoding="utf-8")


if __name__ == "__main__":
    main()
