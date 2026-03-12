from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from app.config import load_settings
from app.schemas import GenerationDefaults, HistoryEntry, HistoryList, ServiceStatus, TTSRequest, VoiceList, VoiceOption
from app.services.orpheus import OrpheusTTSService

settings = load_settings()
service = OrpheusTTSService(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.start_preload()
    yield


app = FastAPI(title="hf-utils Orpheus API", version="0.0.1", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=ServiceStatus)
async def health() -> ServiceStatus:
    return ServiceStatus(**service.status())


@app.get("/api/voices", response_model=VoiceList)
async def voices() -> VoiceList:
    return VoiceList(
        voices=[VoiceOption(**voice) for voice in service.available_voices()],
        default_voice=settings.default_voice,
    )


@app.get("/api/generation-defaults", response_model=GenerationDefaults)
async def generation_defaults() -> GenerationDefaults:
    return GenerationDefaults(
        max_new_tokens=settings.max_new_tokens,
        temperature=settings.temperature,
        top_p=settings.top_p,
        repetition_penalty=settings.repetition_penalty,
        chunk_size=settings.chunk_size,
    )


@app.get("/api/history", response_model=HistoryList)
async def history() -> HistoryList:
    entries = [
        HistoryEntry(
            id=entry.id,
            text=entry.text,
            voice=entry.voice,
            model_id=entry.model_id,
            sample_rate=entry.sample_rate,
            samples=entry.samples,
            duration_seconds=entry.duration_seconds,
            generation_seconds=entry.generation_seconds,
            realtime_factor=entry.realtime_factor,
            created_at=entry.created_at,
            audio_url=f"/api/history/{entry.id}/audio",
            download_url=f"/api/history/{entry.id}/audio?download=1",
        )
        for entry in service.list_history()
    ]
    return HistoryList(entries=entries)


@app.get("/api/history/{generation_id}/audio")
async def history_audio(generation_id: str, download: int = 0) -> Response:
    try:
        audio_bytes = await run_in_threadpool(service.read_history_audio, generation_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown generation id: {generation_id}") from exc

    headers: dict[str, str] = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{generation_id}.wav"'
    return Response(content=audio_bytes, media_type="audio/wav", headers=headers)


@app.post("/api/tts")
async def tts(request: TTSRequest) -> Response:
    try:
        result = await run_in_threadpool(
            service.synthesize,
            request.text,
            request.voice,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        message = str(exc)
        status_code = 503 if "loading" in message.lower() or "not started loading" in message.lower() else 500
        raise HTTPException(status_code=status_code, detail=message) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected synthesis failure: {exc}") from exc

    return Response(
        content=result.wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Sample-Rate": str(result.sample_rate),
            "X-Sample-Count": str(result.samples),
            "X-Audio-Duration-Seconds": f"{result.duration_seconds:.6f}",
            "X-Generation-Seconds": f"{result.generation_seconds:.6f}",
            "X-Realtime-Factor": f"{result.realtime_factor:.6f}",
            "X-Orpheus-Model": result.model_id,
            "X-Orpheus-Voice": result.voice,
            "X-Generation-Id": result.id,
        },
    )
