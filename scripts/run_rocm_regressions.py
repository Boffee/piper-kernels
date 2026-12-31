"""Run the RDNA4 hardware regression suite with an existing ROCm environment."""

import json
import os
import platform
import re
import sys
from importlib.metadata import version
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_MIN_TRITON_VERSION = (3, 9)

# Use this checkout even when the environment has another Piper wheel installed.
sys.path.insert(0, str(_ROOT / "src"))

_SUITE = (
    "tests/attention/piper_attention/test_parity.py",
    "tests/attention/piper_attention/test_amd.py",
    "tests/attention/trellis_kv",
    "tests/attention/test_attention_gate.py",
    "tests/attention/test_attention_sinks.py",
    "tests/attention/test_gqa.py",
    "tests/attention/test_prepare_attention_qkv.py",
    "tests/attention/test_projected_attention.py",
    "tests/attention/test_qk_quantization.py",
    "tests/attention/ring_kv",
    "tests/attention/test_sparse_indexer.py",
    "tests/candidate_selector",
    "tests/cache",
    "tests/conv3d",
    "tests/dynamic_conv",
    "tests/linear/convrot/int8/test_amd.py",
    "tests/linear/convrot/int8/test_residual.py",
    "tests/linear/convrot/int8/test_paired_projection.py",
    "tests/linear/convrot/int8/test_splitk.py",
    "tests/linear/convrot/int8/test_generic.py",
    "tests/linear/convrot/trellis",
    "tests/linear/test_input_gate.py",
    "tests/linear/test_multi_projections.py",
    "tests/linear/test_sandwich_norm.py",
    "tests/moe/test_contracts.py",
    "tests/moe/test_unquantized.py",
    "tests/moe/test_int8.py",
    "tests/moe/test_prefill_and_features.py",
    "tests/moe/test_trellis.py",
    "tests/moe/test_trellis_amd.py",
    "tests/moe/test_trellis_nvidia.py",
    "tests/moe/test_moe_router.py",
    "tests/trellis_format/test_decode.py",
    "tests/trellis_format/test_encode.py",
    "tests/weights/convrot/test_rotation.py",
    "tests/weights/convrot/int8/test_trellis.py",
    "tests/weights/test_fp8.py",
    "tests/weights/test_mxfp.py",
    "tests/ffn",
    "tests/hyper_connections",
    "tests/recurrent",
    "tests/sampling",
    "tests/test_activation.py",
    "tests/test_norm.py",
    "tests/test_stochastic_quantization.py",
    "tests/triton/test_last_cta_gpu.py",
    "tests/attention/sparse_piper_attention/test_dispatch.py",
    "tests/attention/sparse_piper_attention/test_amd_attention.py",
    "tests/attention/convrot_int8_piper/test_amd.py",
    "tests/attention/convrot_int8_piper/test_output.py",
)


def _check_environment() -> None:
    import torch  # noqa: PLC0415
    import triton  # noqa: PLC0415

    from piper_kernels._triton.targets import (  # noqa: PLC0415
        SUPPORTED_AMD_ARCHITECTURES,
        AcceleratorTarget,
    )
    from piper_kernels.attention._piper import dispatch as attention  # noqa: PLC0415
    from piper_kernels.attention._projected.convrot.int8_piper import (  # noqa: PLC0415
        dispatch as fusion,
    )
    from piper_kernels.ops._conv3d.convrot.int8 import dispatch as convolution  # noqa: PLC0415
    from piper_kernels.ops._linear.convrot.int8 import dispatch as linear  # noqa: PLC0415

    if (
        sys.platform not in ("linux", "win32")
        or torch.version.hip is None
        or not torch.cuda.is_available()
    ):
        raise SystemExit(
            "ROCm regressions require Linux or Windows ROCm PyTorch and a visible RDNA4 GPU."
        )
    target = AcceleratorTarget.from_device(torch.device("cuda"))
    if not (target.is_amd_hip and target.architecture in SUPPORTED_AMD_ARCHITECTURES):
        raise SystemExit(f"ROCm regressions require RDNA4 (gfx1200/gfx1201), got {target}.")
    triton_version = tuple(int(part) for part in re.findall(r"\d+", triton.__version__)[:2])
    if triton_version < _MIN_TRITON_VERSION:
        raise SystemExit(
            f"ROCm regressions require Triton 3.9 or newer, got {triton.__version__}. "
            "See docs/environments.md."
        )
    probe = torch.empty(0, device="cuda")
    if not attention.supports_target(target):
        raise SystemExit("ROCm regressions require a native Piper Attention backend.")
    if not convolution.supports_target(target):
        raise SystemExit("ROCm regressions require a native ConvRot INT8 Conv3D backend.")
    if linear.select_linear_backend(probe) is None or fusion.select_output_backend(probe) is None:
        raise SystemExit("ROCm regressions require native INT8 linear and sparse output backends.")
    for head_dim in (64, 128, 256):
        query = torch.empty(0, 0, 0, head_dim, device="cuda")
        if attention.select_attention_backend(query) is None:
            raise SystemExit(f"ROCm regressions require native D{head_dim} sparse attention.")
        if head_dim in (64, 128) and (
            fusion.select_projection_backend(probe, head_dim=head_dim) is None
        ):
            raise SystemExit(f"ROCm regressions require native D{head_dim} sparse projections.")
    environment = {
        "checkout": str(_ROOT),
        "python": platform.python_version(),
        "platform": sys.platform,
        "executable": sys.executable,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "triton": triton.__version__,
        "pytest": version("pytest"),
        "gpu": torch.cuda.get_device_name(),
        "architecture": target.architecture,
    }
    print(json.dumps(environment, indent=2), flush=True)  # noqa: T201


def main() -> int:
    _check_environment()
    import pytest  # noqa: PLC0415

    os.chdir(_ROOT)
    # Serial execution bounds VRAM and isolates tests that count compiled kernels.
    # Clearing addopts also works in provisioned environments without pytest-xdist.
    return int(pytest.main(["-o", "addopts=", "-m", "gpu", "-ra", *_SUITE, *sys.argv[1:]]))


if __name__ == "__main__":
    raise SystemExit(main())
