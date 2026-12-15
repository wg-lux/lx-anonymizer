import sys

from lx_anonymizer.setup.custom_logger import get_logger

logger = get_logger(__name__)


def clear_gpu_memory() -> None:
    """Clear PyTorch's CUDA cache when a model has already loaded PyTorch."""
    if sys.modules.get("torch") is None:
        return

    import torch  # type: ignore[import-not-found]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.debug("Cleared GPU memory.")
