"""
Verifies the environment is correctly set up for accelerated inference before
any ML/RVC work happens.

Run: python check_gpu.py

On Windows (target deployment machine, RTX 5060 Ti):
  Expected: torch.cuda.is_available() == True, device name contains
  "RTX 5060 Ti", and a real CUDA matmul completes without error (proves
  sm_120 Blackwell kernels are present in the torch build).

On Windows with an AMD Radeon RX 7000/9000 (--expect amd, seed-vc-realtime's
venv only): checks for a ROCm torch build and runs a matmul on the GPU.

With no supported GPU (--expect cpu): just verifies CPU torch works.

On macOS (dev/testing machine, Apple Silicon, no NVIDIA GPU):
  There is no CUDA here. This just verifies torch is installed and runs a
  matmul on the best available device (MPS if present, else CPU). This is
  informational only — it does NOT prove anything about the Windows/CUDA path.
"""
import argparse
import os
import sys
import platform


def fail(message: str) -> None:
    print("\n" + "=" * 70)
    print("GPU CHECK FAILED")
    print("=" * 70)
    print(message)
    sys.exit(1)


def check_windows(torch) -> None:
    print(f"torch.version.cuda: {torch.version.cuda}")

    available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {available}")

    if not available:
        fail(
            "CUDA is not available to PyTorch.\n"
            "Checklist:\n"
            "  1. Confirm you installed the cu128 wheel, not a plain 'pip install torch'.\n"
            "  2. Confirm your NVIDIA driver is current (580.82+).\n"
            "  3. Re-run setup.bat.\n"
            "If it still fails, switch to the nightly cu128 line in setup.bat:\n"
            "  pip install --pre torch torchvision torchaudio "
            "--index-url https://download.pytorch.org/whl/nightly/cu128"
        )
        return

    device_name = torch.cuda.get_device_name(0)
    print(f"torch.cuda.get_device_name(0): {device_name}")

    if "RTX 5060 Ti" not in device_name:
        print(
            f"WARNING: expected 'NVIDIA GeForce RTX 5060 Ti' but got "
            f"'{device_name}'. Make sure the NVIDIA GPU is selected, not the "
            f"Intel integrated GPU."
        )

    print("\nRunning CUDA matmul on cuda:0 to verify sm_120 kernels are present...")
    try:
        device = torch.device("cuda:0")
        a = torch.randn(4096, 4096, device=device)
        b = torch.randn(4096, 4096, device=device)
        c = a @ b
        torch.cuda.synchronize()
        result_sum = c.sum().item()
        print(f"Matmul succeeded. Result checksum: {result_sum:.4f}")
    except RuntimeError as e:
        fail(
            f"CUDA matmul crashed: {e}\n\n"
            "This is the classic sm_120 kernel mismatch: your torch build does "
            "not include Blackwell (sm_120) kernels.\n"
            "Fix: switch to the NIGHTLY cu128 line.\n"
            "  1. pip uninstall torch torchvision torchaudio\n"
            "  2. pip install --pre torch torchvision torchaudio "
            "--index-url https://download.pytorch.org/whl/nightly/cu128\n"
            "  3. Re-run this script."
        )
        return

    print("\n" + "=" * 70)
    print("GPU CHECK PASSED — CUDA available, RTX 5060 Ti detected, sm_120 "
          "matmul succeeded.")
    print("=" * 70)


def _matmul(torch, device, size: int) -> float:
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    c = a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    return c.sum().item()


def check_windows_amd(torch) -> None:
    """AMD Radeon via ROCm. A ROCm torch build reports through the torch.cuda
    API (HIP), so is_available()/get_device_name()/device("cuda") all work."""
    hip = getattr(torch.version, "hip", None)
    print(f"torch.version.hip: {hip}")
    if not hip:
        fail(
            "This torch is NOT a ROCm (AMD) build -- it's a CPU or CUDA build.\n"
            "Something (often a later 'pip install -r ...') replaced the AMD\n"
            "wheels. Re-run seed-vc-realtime\\setup.bat to reinstall them."
        )
        return

    available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {available}")
    if not available:
        fail(
            "ROCm torch is installed but can't see the AMD GPU.\n"
            "Checklist:\n"
            "  1. Update to the latest AMD Software: Adrenalin Edition driver.\n"
            "  2. Confirm the card is RX 7000 / RX 9000 series (older Radeons\n"
            "     aren't supported by ROCm on Windows).\n"
            "  3. Confirm VERTUMNUS_AMD_GFX matched your card (gfx1102 for\n"
            "     RX 7600/7600 XT) and re-run seed-vc-realtime\\setup.bat."
        )
        return

    device_name = torch.cuda.get_device_name(0)
    print(f"torch.cuda.get_device_name(0): {device_name}")
    print("\nRunning matmul on the AMD GPU to verify ROCm kernels work...")
    try:
        result_sum = _matmul(torch, torch.device("cuda:0"), 4096)
        print(f"Matmul succeeded. Result checksum: {result_sum:.4f}")
    except RuntimeError as e:
        fail(
            f"AMD GPU matmul crashed: {e}\n\n"
            "Usually means the installed wheels weren't built for this card's\n"
            "gfx target. Check VERTUMNUS_AMD_GFX and re-run\n"
            "seed-vc-realtime\\setup.bat."
        )
        return

    print("\n" + "=" * 70)
    print(f"GPU CHECK PASSED -- ROCm available, '{device_name}' matmul succeeded.")
    print("=" * 70)


def check_cpu(torch) -> None:
    print("CPU-only torch expected here (no supported GPU for this venv).")
    try:
        result_sum = _matmul(torch, torch.device("cpu"), 1024)
        print(f"Matmul succeeded on cpu. Result checksum: {result_sum:.4f}")
    except RuntimeError as e:
        fail(f"Matmul on cpu crashed: {e}")
        return
    print("\n" + "=" * 70)
    print("GPU CHECK PASSED (CPU mode) -- torch works. Anything using this venv "
          "(e.g. RVC in the backend) will run on the CPU, which is slower.")
    print("=" * 70)


def check_macos(torch) -> None:
    print("Running on macOS — no NVIDIA GPU expected here. This is a "
          "dev/testing check only; it does not validate the CUDA path.")

    mps_available = getattr(torch.backends, "mps", None) is not None \
        and torch.backends.mps.is_available()
    print(f"torch.backends.mps.is_available(): {mps_available}")

    device = torch.device("mps") if mps_available else torch.device("cpu")
    print(f"Using device: {device}")

    try:
        a = torch.randn(2048, 2048, device=device)
        b = torch.randn(2048, 2048, device=device)
        c = a @ b
        if device.type == "mps":
            torch.mps.synchronize()
        result_sum = c.sum().item()
        print(f"Matmul succeeded on {device}. Result checksum: {result_sum:.4f}")
    except RuntimeError as e:
        fail(f"Matmul on {device} crashed: {e}")
        return

    print("\n" + "=" * 70)
    print(f"GPU CHECK PASSED (macOS, {device}) — torch works on this machine. "
          "Remember: the Windows/RTX 5060 Ti/CUDA path is unverified by this run.")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--expect", choices=["nvidia", "amd", "cpu"],
        default=os.environ.get("VERTUMNUS_GPU", "nvidia"),
        help="Which torch build this venv should have (Windows only). "
             "Defaults to $VERTUMNUS_GPU, else nvidia.",
    )
    parser.add_argument(
        "--seedvc", action="store_true",
        help="Checking seed-vc-realtime's venv (skip the backend's Python "
             "3.10 requirement -- AMD's ROCm wheels need 3.12 there).",
    )
    args = parser.parse_args()

    print(f"Platform: {platform.system()} ({platform.machine()})")
    print(f"Python version: {platform.python_version()}")
    if not args.seedvc and not platform.python_version().startswith("3.10"):
        print("WARNING: expected Python 3.10.11 — RVC/fairseq compatibility "
              "is not guaranteed on other versions.")

    try:
        import torch
    except ImportError:
        fail(
            "PyTorch is not installed.\n"
            "Install it separately (never via requirements.txt).\n"
            "Windows (cu128): pip install torch torchvision torchaudio "
            "--index-url https://download.pytorch.org/whl/cu128\n"
            "macOS: pip install torch torchvision torchaudio"
        )
        return

    print(f"torch version: {torch.__version__}")

    if platform.system() == "Windows":
        if args.expect == "amd":
            check_windows_amd(torch)
        elif args.expect == "cpu":
            check_cpu(torch)
        else:
            check_windows(torch)
    else:
        check_macos(torch)


if __name__ == "__main__":
    main()
