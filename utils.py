"""Shared helpers used across the project."""
import torch


def check_device(verbose=False) -> str:
    """
    Determine the best available PyTorch compute device.

    Checks for CUDA first, then Apple's Metal Performance Shaders (MPS),
    and falls back to the CPU if neither accelerator is available.

    Returns
    -------
    str
        Device name: ``"cuda"``, ``"mps"``, or ``"cpu"``.
    """
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    if verbose:
        print(f"Using device: {device}")
    return device
