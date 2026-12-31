"""Windows bootstrap. Load Torch's CUDA DLLs before Qt and ONNX Runtime."""

import sys
import torch
import onnxruntime as ort
from openvocal import compute


def main():
    cpu = sys.argv[1:2] == ["--cpu"]
    if cpu:
        del sys.argv[1]
    devices = compute.devices("cpu" if cpu else "cuda")
    if devices != ["cpu"]:
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("The CUDA environment needs onnxruntime-gpu.")
        ort.preload_dlls()
        for index, name in enumerate(devices):
            print(name, torch.cuda.get_device_name(index), flush=True)
    else:
        print("CPU processing selected.", flush=True)
    if sys.argv[1:2] == ["--setup"]:
        return 0
    from openvocal.__main__ import main as launch

    return launch()


if __name__ == "__main__":
    raise SystemExit(main())
