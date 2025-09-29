"""
Pure voice conversion endpoints (no text-to-speech generation).
"""

import asyncio
import io
import os
import tempfile
from typing import Optional, Tuple, List

import torch
import torchaudio as ta
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse

from app.core import (
    add_route_aliases,
    cleanup_memory,
    get_memory_info,
    get_voice_library,
    start_tts_request,
    TTSStatus,
    update_tts_status,
)
from app.core.vc_model import get_vc_model, get_vc_device
from app.config import Config


base_router = APIRouter()
router = add_route_aliases(base_router)

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def _detect_device() -> str:
    device = get_vc_device()
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _save_upload_to_temp(upload: UploadFile) -> str:
    ext = os.path.splitext(upload.filename or "")[1].lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": {
                    "message": f"Unsupported audio format: {ext or 'unknown'}",
                    "type": "invalid_request_error",
                }
            },
        )

    fd, temp_path = tempfile.mkstemp(suffix=ext, prefix="vc_upload_")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(upload.file.read())
    finally:
        upload.file.close()

    return temp_path


async def _prepare_reference_voice(
    voice: Optional[str], reference_file: Optional[UploadFile]
) -> Tuple[str, str, Optional[str]]:
    """Resolve voice sample path and language.

    Returns (path, language, temp_path_to_cleanup).
    """
    temp_path = None

    if reference_file is not None:
        temp_path = _save_upload_to_temp(reference_file)
        return temp_path, "en", temp_path

    voice_library = get_voice_library()
    if voice:
        resolved_path = voice_library.get_voice_path(voice)
        resolved_language = voice_library.get_voice_language(voice)
        if resolved_path:
            return resolved_path, resolved_language or "en", None

    return Config.VOICE_SAMPLE_PATH, "en", None


def _tensor_to_temp(audio_tensor: torch.Tensor, sample_rate: int, temp_paths: List[str]) -> str:
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="vc_iter_")
    os.close(fd)
    waveform = audio_tensor
    if waveform.ndim == 3:
        waveform = waveform.squeeze(0)
    ta.save(path, waveform.cpu(), sample_rate)
    temp_paths.append(path)
    return path


async def _convert_voice(
    source_path: str,
    target_path: str,
    language: str,
    request_id: str,
    refinement_passes: int,
) -> Tuple[torch.Tensor, int, List[str]]:
    update_tts_status(request_id, TTSStatus.GENERATING_AUDIO, "Loading VC model")
    model = await get_vc_model(language)
    sample_rate = getattr(model, "sr", 24000)
    loop = asyncio.get_event_loop()

    temp_paths: List[str] = []
    current_input = source_path
    result_tensor: torch.Tensor = None  # type: ignore

    for iteration in range(refinement_passes):
        iteration_num = iteration + 1
        update_tts_status(
            request_id,
            TTSStatus.GENERATING_AUDIO,
            f"Voice conversion pass {iteration_num}/{refinement_passes}",
            current_chunk=iteration_num,
            total_chunks=refinement_passes,
        )

        def _generate(path: str) -> torch.Tensor:
            return model.generate(audio=path, target_voice_path=target_path)

        result_tensor = await loop.run_in_executor(None, lambda p=current_input: _generate(p))

        safe_memory_usage = None
        if Config.ENABLE_MEMORY_MONITORING:
            safe_memory_usage = get_memory_info()
            update_tts_status(
                request_id,
                TTSStatus.GENERATING_AUDIO,
                f"Voice conversion pass {iteration_num}/{refinement_passes}",
                current_chunk=iteration_num,
                total_chunks=refinement_passes,
                memory_usage=safe_memory_usage,
            )

        if iteration_num < refinement_passes:
            current_input = _tensor_to_temp(result_tensor, sample_rate, temp_paths)

    if result_tensor is None:
        raise RuntimeError("Voice conversion failed to produce output")

    return result_tensor, sample_rate, temp_paths


async def _cleanup_temp_files(*paths: Optional[str]) -> None:
    for path in paths:
        if isinstance(path, list):
            await _cleanup_temp_files(*path)
            continue
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass


@router.post(
    "/audio/voice-change",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"audio/wav": {}}},
        400: {"model": dict},
        500: {"model": dict},
    },
    summary="Convert source audio to a target voice",
    description="Pure voice conversion endpoint. Upload a source audio clip and either select a library voice or upload a target sample.",
)
async def voice_change(
    source_file: UploadFile = File(..., description="Source audio to convert"),
    target_voice: Optional[str] = Form(None, description="Voice name or alias from the library"),
    target_file: Optional[UploadFile] = File(None, description="Optional target voice audio sample"),
    refinement_passes: int = Form(1, ge=1, le=5, description="Number of refinement passes (1-5)"),
):
    device = _detect_device()

    request_id = start_tts_request(
        text="",
        voice_source="voice_change",
        parameters={
            "device": device,
            "target_voice": target_voice,
            "refinement_passes": refinement_passes,
        },
    )

    update_tts_status(request_id, TTSStatus.INITIALIZING, "Validating inputs")

    temp_source = None
    target_cleanup = None
    iteration_cleanup: List[str] = []

    try:
        temp_source = _save_upload_to_temp(source_file)

        target_path, language, target_cleanup = await _prepare_reference_voice(target_voice, target_file)
        if not target_path or not os.path.exists(target_path):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": {
                        "message": "Unable to resolve target voice",
                        "type": "invalid_request_error",
                    }
                },
            )

        result_tensor, sample_rate, iteration_cleanup = await _convert_voice(
            source_path=temp_source,
            target_path=target_path,
            language=language,
            request_id=request_id,
            refinement_passes=refinement_passes,
        )

        buffer = io.BytesIO()
        waveform = result_tensor
        if waveform.ndim == 3:
            waveform = waveform.squeeze(0)
        ta.save(buffer, waveform.cpu(), sample_rate, format="wav")
        buffer.seek(0)

        update_tts_status(request_id, TTSStatus.COMPLETED, "Voice conversion completed")

        return StreamingResponse(
            io.BytesIO(buffer.getvalue()),
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=voice_change.wav"},
        )

    except HTTPException:
        raise
    except Exception as exc:
        update_tts_status(request_id, TTSStatus.ERROR, error_message=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": {"message": str(exc), "type": "voice_conversion_error"}},
        )
    finally:
        await _cleanup_temp_files(temp_source, target_cleanup, iteration_cleanup)
        if Config.ENABLE_MEMORY_MONITORING:
            cleanup_memory()
