"""
Jingle generation API server built on ACE-Step.

POST /jingles          synchronous: returns the generated WAV
POST /jingles/async    fire-and-forget: returns a job id
GET  /jingles/{job_id} poll job status / download the result
GET  /health           liveness probe
GET  /                 OpenAPI docs redirect

The ACE-Step pipeline (~3.5B params) is loaded once at startup and
guarded by an async lock so concurrent requests are serialized through
the single GPU. Outputs are written under ./outputs/<job_id>.wav.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import math

import torch
import torchaudio
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from acestep.pipeline_ace_step import ACEStepPipeline


# --------------------------------------------------------------------------- #
# Config (override via environment variables)
# --------------------------------------------------------------------------- #
CHECKPOINT_DIR = os.environ.get("ACE_CHECKPOINT_DIR") or None  # auto-download if None
DEVICE_ID = int(os.environ.get("ACE_DEVICE_ID", "0"))
DTYPE = os.environ.get("ACE_DTYPE", "bfloat16")  # bfloat16 | float32
TORCH_COMPILE = os.environ.get("ACE_TORCH_COMPILE", "false").lower() == "true"
CPU_OFFLOAD = os.environ.get("ACE_CPU_OFFLOAD", "false").lower() == "true"
OVERLAPPED_DECODE = os.environ.get("ACE_OVERLAPPED_DECODE", "false").lower() == "true"

OUTPUT_DIR = Path(os.environ.get("ACE_OUTPUT_DIR", "outputs")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STATIC_DIR = Path(__file__).parent / "static"


# --------------------------------------------------------------------------- #
# Pipeline singleton + lock
# --------------------------------------------------------------------------- #
_pipeline: Optional[ACEStepPipeline] = None
_pipeline_lock = asyncio.Lock()
_jobs: dict[str, dict] = {}  # in-memory job registry (good enough for single worker)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the server boots."""
    global _pipeline
    os.environ["CUDA_VISIBLE_DEVICES"] = str(DEVICE_ID)
    _pipeline = ACEStepPipeline(
        checkpoint_dir=CHECKPOINT_DIR,
        dtype=DTYPE,
        torch_compile=TORCH_COMPILE,
        cpu_offload=CPU_OFFLOAD,
        overlapped_decode=OVERLAPPED_DECODE,
    )
    # Warm-load weights so the first request isn't penalized.
    _pipeline.load_checkpoint(_pipeline.checkpoint_dir)
    _pipeline.loaded = True
    yield
    _pipeline = None


app = FastAPI(
    title="ACE-Step Jingle API",
    description="Generate short vocal jingles in a specified genre from lyrics.",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
SECTION_MARKER_RE = re.compile(r"\[[a-zA-Z][^\]]*\]")


class JingleRequest(BaseModel):
    """User-facing jingle generation request.

    Only `lyrics` and `genre` are required. Everything else has jingle-friendly
    defaults but can be overridden for power users.
    """

    lyrics: str = Field(
        ...,
        description=(
            "Lyrics to sing. Section tags like [verse], [chorus], [bridge] are "
            "respected; if none are present the text is wrapped as a single [verse]."
        ),
        min_length=1,
    )
    genre: str = Field(
        ...,
        description=(
            "Music genre / style tags, comma-separated. "
            "Examples: 'upbeat pop, female vocal', 'corporate jingle, brass, 120bpm'."
        ),
        min_length=1,
    )
    duration: float = Field(
        15.0,
        ge=5.0,
        le=60.0,
        description="Length of the jingle in seconds (5–60).",
    )
    mood: Optional[str] = Field(
        None, description="Optional extra mood tags appended to the genre prompt."
    )
    bpm: Optional[int] = Field(
        None, ge=40, le=220, description="Optional tempo hint added to the prompt."
    )
    seed: Optional[int] = Field(
        None,
        description="Random seed for reproducibility. Omit for a random seed.",
    )

    # ---- Looping ---------------------------------------------------------- #
    loop: bool = Field(
        False,
        description=(
            "If true, post-process the output with an equal-power crossfade "
            "between its tail and head so the file plays seamlessly on repeat. "
            "Note: ACE-Step is generated unaware of looping — instrumental "
            "prompts and beat-aligned durations give the cleanest seams."
        ),
    )
    loop_crossfade: float = Field(
        0.5,
        ge=0.05,
        le=2.0,
        description="Crossfade length in seconds when `loop=true` (0.05–2.0).",
    )

    # ---- Power-user knobs ------------------------------------------------- #
    infer_step: int = Field(60, ge=10, le=200, description="Diffusion steps.")
    guidance_scale: float = Field(15.0, ge=1.0, le=30.0)
    scheduler_type: str = Field("euler", pattern="^(euler|heun|pingpong)$")
    cfg_type: str = Field("apg", pattern="^(apg|cfg|cfg_star)$")
    omega_scale: float = Field(10.0)
    guidance_interval: float = Field(0.5, ge=0.0, le=1.0)
    guidance_interval_decay: float = Field(0.0)
    min_guidance_scale: float = Field(3.0)
    use_erg_tag: bool = True
    use_erg_lyric: bool = True
    use_erg_diffusion: bool = True
    format: str = Field("wav", pattern="^(wav|mp3|flac|ogg)$")

    @field_validator("lyrics")
    @classmethod
    def _ensure_section_tag(cls, v: str) -> str:
        v = v.strip()
        if not SECTION_MARKER_RE.search(v):
            # ACE-Step's lyric encoder uses section tags as boundary cues; wrap
            # plain text into a [verse] block so the model has structure to anchor on.
            v = "[verse]\n" + v
        return v


class JingleSyncResponse(BaseModel):
    job_id: str
    audio_path: str
    duration: float
    seed: int
    prompt: str
    generation_seconds: float


class JingleJob(BaseModel):
    job_id: str
    status: str  # queued | running | done | error
    audio_path: Optional[str] = None
    error: Optional[str] = None
    created_at: float
    finished_at: Optional[float] = None


# --------------------------------------------------------------------------- #
# Generation core
# --------------------------------------------------------------------------- #
def _build_prompt(req: JingleRequest) -> str:
    parts = [req.genre.strip()]
    if req.mood:
        parts.append(req.mood.strip())
    if req.bpm is not None:
        parts.append(f"{req.bpm}bpm")
    if req.loop:
        # Style cue: nudges the model away from intro/outro sweeps that ruin seams.
        parts.append("seamless looping jingle, no intro, no outro")
    return ", ".join(p for p in parts if p)


def _make_loopable(audio_path: str, crossfade_seconds: float) -> tuple[str, float]:
    """Apply an equal-power crossfade so the file wraps seamlessly on repeat.

    Reads the file in, blends its last ``N`` samples (faded out) onto its first
    ``N`` samples (faded in), truncates the original tail, and writes the
    result in place. After this, concatenating the file with itself produces a
    waveform that is continuous at the boundary.

    Returns the (path, new_duration_seconds).
    """
    waveform, sr = torchaudio.load(audio_path)
    total_samples = waveform.shape[-1]
    n = int(crossfade_seconds * sr)
    # Don't let the crossfade swallow more than a quarter of the audio.
    n = max(1, min(n, total_samples // 4))

    t = torch.linspace(0.0, 1.0, n, dtype=waveform.dtype)
    fade_in = torch.sin(t * (math.pi / 2))
    fade_out = torch.cos(t * (math.pi / 2))

    head = waveform[..., :n]
    tail = waveform[..., -n:]
    blended = head * fade_in + tail * fade_out

    looped = waveform[..., :-n].clone()
    looped[..., :n] = blended

    torchaudio.save(audio_path, looped, sr)
    return audio_path, looped.shape[-1] / sr


def _run_pipeline(req: JingleRequest, save_path: Path) -> dict:
    """Blocking call into ACE-Step. Caller holds the lock."""
    assert _pipeline is not None
    prompt = _build_prompt(req)
    seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "big")

    # When looping, generate extra audio so the crossfade can carve a seamless
    # wrap-point without shortening the user's requested duration.
    gen_duration = req.duration
    if req.loop:
        gen_duration = min(60.0, req.duration + req.loop_crossfade)

    start = time.time()
    outputs = _pipeline(
        format=req.format,
        audio_duration=gen_duration,
        prompt=prompt,
        lyrics=req.lyrics,
        infer_step=req.infer_step,
        guidance_scale=req.guidance_scale,
        scheduler_type=req.scheduler_type,
        cfg_type=req.cfg_type,
        omega_scale=req.omega_scale,
        manual_seeds=[seed],
        guidance_interval=req.guidance_interval,
        guidance_interval_decay=req.guidance_interval_decay,
        min_guidance_scale=req.min_guidance_scale,
        use_erg_tag=req.use_erg_tag,
        use_erg_lyric=req.use_erg_lyric,
        use_erg_diffusion=req.use_erg_diffusion,
        save_path=str(save_path),
    )
    elapsed = time.time() - start

    # Pipeline returns [path_0, path_1, ..., input_params_dict].
    audio_paths = [p for p in outputs if isinstance(p, str)]
    if not audio_paths:
        raise RuntimeError("ACE-Step did not return an audio path")

    audio_path = audio_paths[0]
    final_duration = gen_duration
    if req.loop:
        _, final_duration = _make_loopable(audio_path, req.loop_crossfade)

    return {
        "audio_path": audio_path,
        "prompt": prompt,
        "seed": seed,
        "generation_seconds": elapsed,
        "final_duration": final_duration,
    }


async def _generate_with_lock(req: JingleRequest, save_path: Path) -> dict:
    async with _pipeline_lock:
        return await asyncio.to_thread(_run_pipeline, req, save_path)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
async def index():
    return RedirectResponse(url="/ui")


@app.get("/ui", include_in_schema=False, response_class=HTMLResponse)
async def ui():
    ui_path = STATIC_DIR / "ui.html"
    if not ui_path.is_file():
        raise HTTPException(status_code=404, detail="UI not installed")
    return HTMLResponse(ui_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    return {
        "status": "ok" if _pipeline is not None and _pipeline.loaded else "loading",
        "device": str(getattr(_pipeline, "device", "unknown")),
        "dtype": str(getattr(_pipeline, "dtype", "unknown")),
    }


@app.post("/jingles", response_model=JingleSyncResponse)
async def generate_jingle(req: JingleRequest):
    job_id = uuid.uuid4().hex
    save_path = OUTPUT_DIR / f"{job_id}.{req.format}"
    try:
        result = await _generate_with_lock(req, save_path)
    except Exception as exc:  # surfaced to the client
        raise HTTPException(status_code=500, detail=f"generation failed: {exc}") from exc

    return JingleSyncResponse(
        job_id=job_id,
        audio_path=result["audio_path"],
        duration=result["final_duration"],
        seed=result["seed"],
        prompt=result["prompt"],
        generation_seconds=result["generation_seconds"],
    )


@app.post("/jingles/async", response_model=JingleJob, status_code=202)
async def generate_jingle_async(req: JingleRequest, background: BackgroundTasks):
    job_id = uuid.uuid4().hex
    save_path = OUTPUT_DIR / f"{job_id}.{req.format}"
    _jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "audio_path": None,
        "error": None,
        "created_at": time.time(),
        "finished_at": None,
    }

    async def _job():
        _jobs[job_id]["status"] = "running"
        try:
            result = await _generate_with_lock(req, save_path)
            _jobs[job_id].update(
                status="done",
                audio_path=result["audio_path"],
                finished_at=time.time(),
            )
        except Exception as exc:
            _jobs[job_id].update(
                status="error", error=str(exc), finished_at=time.time()
            )

    background.add_task(_job)
    return JingleJob(**_jobs[job_id])


@app.get("/jingles/{job_id}", response_model=JingleJob)
async def get_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return JingleJob(**job)


@app.get("/jingles/{job_id}/audio")
async def download_job_audio(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=f"job status is {job['status']}")
    return FileResponse(
        job["audio_path"],
        media_type="audio/wav",
        filename=Path(job["audio_path"]).name,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.environ.get("ACE_HOST", "0.0.0.0"),
        port=int(os.environ.get("ACE_PORT", "8000")),
        reload=False,
        workers=1,  # single GPU — never fork.
    )
