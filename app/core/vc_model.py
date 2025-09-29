from __future__ import annotations

import asyncio
from typing import Optional

from chatterbox.vc import ChatterboxVC

from app.config import detect_device


_model_cache: Optional[ChatterboxVC] = None
_model_task: Optional[asyncio.Task] = None
_cache_lock = asyncio.Lock()
_device: Optional[str] = None


async def _load_model() -> ChatterboxVC:
    global _device

    if _device is None:
        _device = detect_device()
        print(f"Initializing Chatterbox VC model on {_device}")

    loop = asyncio.get_event_loop()

    def _loader() -> ChatterboxVC:
        print(f"Loading Chatterbox VC model (English only) on {_device}")
        model = ChatterboxVC.from_pretrained(device=_device)
        print(f"✓ Chatterbox VC model ready on {_device}")
        return model

    return await loop.run_in_executor(None, _loader)


async def get_vc_model(language: Optional[str] = None, force_reload: bool = False) -> ChatterboxVC:
    """Get (and initialize if necessary) the VC model. Language parameter is ignored (English only)."""
    global _model_cache, _model_task

    async with _cache_lock:
        if force_reload and _model_cache is not None:
            _model_cache = None

        if _model_cache is not None:
            return _model_cache

        if _model_task is None:
            _model_task = asyncio.create_task(_load_model())

        task = _model_task

    try:
        model = await task
    except Exception:
        async with _cache_lock:
            _model_task = None
        raise

    async with _cache_lock:
        _model_cache = model
        _model_task = None

    return model


def get_vc_device() -> Optional[str]:
    """Return the device currently used for VC models."""
    return _device


__all__ = ["get_vc_model", "get_vc_device"]
