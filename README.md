# ACE-Step Jingle API

A small FastAPI server + browser UI on top of
[ACE-Step](https://github.com/ace-step/ACE-Step) for generating short vocal
jingles in a chosen musical genre from raw lyrics.

```bash
curl -s http://localhost:8000/jingles \
  -H 'Content-Type: application/json' \
  -d '{
    "lyrics": "Fresh from the oven, SunnyLoaf!",
    "genre": "upbeat acoustic pop, cheerful female vocal, ukulele",
    "duration": 15,
    "bpm": 120
  }'
```

- **`POST /jingles`** — synchronous generation
- **`POST /jingles/async`** + **`GET /jingles/{id}`** — for longer runs
- **`GET /ui`** — interactive browser UI (screenshot-worthy without a screenshot)
- **`GET /docs`** — OpenAPI / Swagger

Single-GPU, single-process, model held in memory; concurrent requests are
serialized through an `asyncio.Lock`.

---

## Contents

1. [Install](#install)
2. [Run](#run)
3. [The browser UI](#the-browser-ui)
4. [HTTP API reference](#http-api-reference)
5. [Writing good jingles](#writing-good-jingles)
6. [Looping jingles](#looping-jingles)
7. [Quality knobs and model alternatives](#quality-knobs-and-model-alternatives)
8. [Troubleshooting](#troubleshooting)
9. [License](#license)

---

## Install

Requires Python **3.10 or 3.11** (3.11 recommended) and an NVIDIA GPU with
**≥ 8 GB VRAM**. The ACE-Step checkpoint is ~10 GB and is downloaded from
Hugging Face on first run into `~/.cache/ace-step/checkpoints` (override with
`ACE_CHECKPOINT_DIR`).

```bash
# 1. clone
git clone https://github.com/jmsalash/ace-step-jingle-api.git
cd ace-step-jingle-api

# 2. fresh virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. install PyTorch matching your CUDA driver FIRST.
#    Otherwise pip resolves to the CPU wheel and inference falls back to CPU
#    (look for NNPACK warnings + a "device: cpu" in /health).
#    Check `nvidia-smi` top-right for your driver's CUDA version, then:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# (use cu121 / cu118 if your driver is older — the wheel only needs to be ≤ driver)

# 4. install ACE-Step + server extras
pip install -r requirements.txt
```

## Run

```bash
python server.py
# then browse http://<host>:8000/ui
```

### Environment variables

| Variable                 | Default                          | Purpose                              |
| ------------------------ | -------------------------------- | ------------------------------------ |
| `ACE_HOST`               | `0.0.0.0`                        | Bind address                         |
| `ACE_PORT`               | `8000`                           | Bind port                            |
| `ACE_CHECKPOINT_DIR`     | `~/.cache/ace-step/checkpoints`  | Where the model weights live         |
| `ACE_DEVICE_ID`          | `0`                              | CUDA device index                    |
| `ACE_DTYPE`              | `bfloat16`                       | `bfloat16` or `float32`              |
| `ACE_CPU_OFFLOAD`        | `false`                          | Stage model parts on CPU between phases (lower VRAM, ~1–2s slower per request) |
| `ACE_OVERLAPPED_DECODE`  | `false`                          | Sliding-window DCAE/vocoder decode (lower VRAM)         |
| `ACE_TORCH_COMPILE`      | `false`                          | `torch.compile` the transformer (slow first call, faster after) |
| `ACE_OUTPUT_DIR`         | `./outputs`                      | Where generated audio is written     |

**For 8 GB cards, the recommended baseline is:**
```bash
ACE_CPU_OFFLOAD=true ACE_OVERLAPPED_DECODE=true \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python server.py
```

### Exposing the server on a LAN

The default bind is `0.0.0.0:8000`, so it's reachable from other machines on
your network once the firewall lets the port through:

```bash
sudo ufw allow 8000/tcp                            # Ubuntu / Debian
# or:
sudo firewall-cmd --add-port=8000/tcp --permanent && sudo firewall-cmd --reload
```

On cloud VMs (AWS / GCP / Azure) you also need to open port 8000 in the
security group / VPC firewall.

If you can't open ports, an SSH tunnel works:

```bash
ssh -L 8000:localhost:8000 user@<server-ip>
# then browse http://localhost:8000/ui on your laptop
```

## The browser UI

Open `/ui` (or just `/`, which redirects). You get:

- Genre input + preset chips (Upbeat pop, Corporate, Trap, Acoustic folk,
  Rock, EDM, Lo-fi, Country)
- Lyrics textarea (section tags `[verse]/[chorus]/[bridge]` optional)
- Duration / BPM / Seed numbers, mood text
- Loop checkbox (see [Looping jingles](#looping-jingles))
- Collapsible **Advanced** for `infer_step`, `guidance_scale`, scheduler,
  CFG type
- A live health pill (polls `/health` every 10 s)

The UI submits to the async endpoint and polls until done, so it doesn't trip
HTTP idle timeouts on long runs.

## HTTP API reference

### `POST /jingles` — synchronous

Generates the jingle and returns metadata + the on-disk path. The audio is
also reachable at `/jingles/{job_id}/audio`.

Response:

```json
{
  "job_id": "5b…",
  "audio_path": "/abs/path/outputs/5b….wav",
  "duration": 15.0,
  "seed": 2847193041,
  "prompt": "upbeat acoustic pop, cheerful female vocal, ukulele, 120bpm",
  "generation_seconds": 18.4
}
```

### `POST /jingles/async` — fire and forget

Returns `202` plus a `job_id`. Poll `GET /jingles/{job_id}` until `status`
becomes `done`, then download via `GET /jingles/{job_id}/audio`.

### `GET /jingles/{job_id}` and `GET /jingles/{job_id}/audio`

Job status and the audio file respectively.

### `GET /health`

```json
{ "status": "ok", "device": "cuda:0", "dtype": "torch.bfloat16" }
```

### Request body

| Field             | Required | Default     | Notes                                                                  |
| ----------------- | -------- | ----------- | ---------------------------------------------------------------------- |
| `lyrics`          | yes      | —           | Plain text or with `[verse] / [chorus] / [bridge]` markers.            |
| `genre`           | yes      | —           | Comma-separated style tags. More specific is better.                   |
| `duration`        | no       | `15`        | Seconds, 5–60.                                                         |
| `mood`            | no       | —           | Extra style tags appended to the prompt.                               |
| `bpm`             | no       | —           | Tempo hint; appended to the prompt as e.g. `"120bpm"`.                 |
| `seed`            | no       | random      | Integer for reproducible runs.                                         |
| `loop`            | no       | `false`     | See [Looping jingles](#looping-jingles).                               |
| `loop_crossfade`  | no       | `0.5`       | Crossfade length in seconds (0.05–2.0).                                |
| `infer_step`      | no       | `60`        | Diffusion steps; raise for quality, lower for speed.                   |
| `guidance_scale`  | no       | `15`        | CFG strength.                                                          |
| `scheduler_type`  | no       | `euler`     | `euler`, `heun`, or `pingpong`.                                        |
| `cfg_type`        | no       | `apg`       | `apg`, `cfg`, or `cfg_star`.                                           |
| `format`          | no       | `wav`       | `wav`, `mp3`, `flac`, or `ogg`.                                        |

If your `lyrics` text has no section marker like `[verse]`, the server
auto-wraps it in `[verse]` — ACE-Step's lyric encoder uses these tags as
structural cues for the singing voice.

## Writing good jingles

Three things that matter most, in this order:

1. **Lyric density.** Pop vocals deliver roughly **2–3 syllables/second**, so
   for a 15 s jingle aim for **≤ 30 syllables** (≈ 20–25 mora in Japanese,
   15–20 short English words). Past that, the model drops or slurs lines.
2. **One language per line.** Language detection runs per *line*. Lines mixing
   e.g. English and Japanese get classified as one language and the rest gets
   garbled. Put the brand name on its own line if it's a different script.
3. **Genre prompt anchoring the vocal language.** If you want Japanese
   vocals, your genre needs cues like `"j-pop"`, `"japanese female vocal"`,
   `"city pop"`. Generic `"pop, female vocal"` will pull toward English
   phonemes.

Worked example — a 15 s Japanese pop jingle:

```json
{
  "lyrics": "[chorus]\n美味しいパン、SunnyLoaf\n毎朝焼きたて、笑顔のパン",
  "genre": "j-pop jingle, bright female vocal, ukulele, claps, 128bpm",
  "duration": 15,
  "bpm": 128,
  "mood": "sunny, warm, cheerful",
  "infer_step": 80,
  "guidance_scale": 13
}
```

Why the deltas from defaults:

- `infer_step: 80` tightens articulation on short clips.
- `guidance_scale: 13` (down from 15) is the sweet spot for jingles — 15 tends
  to over-shoot into a "shouty" / muddy mix on short pieces.
- BPM appears in *both* `bpm` and inside the genre string; the prompt
  encoder picks it up more reliably when redundant.

## Looping jingles

Set `loop: true` and the server generates a touch of extra audio, then
applies an equal-power crossfade between the tail and head so the file plays
seamlessly on repeat. Defaults to a 500 ms crossfade.

```json
{
  "lyrics": "[chorus]\nFresh from the oven, SunnyLoaf",
  "genre": "instrumental jingle, ukulele, claps, light bass, 120bpm",
  "duration": 16,
  "bpm": 120,
  "loop": true,
  "loop_crossfade": 0.4,
  "guidance_scale": 12,
  "infer_step": 80
}
```

Tips for actually-good loops:

- **Instrumental loops > vocal loops.** A vocal caught mid-syllable at the
  seam will sound weird no matter how clean the crossfade. For vocal loops,
  write lyrics that *end on a held vowel* and *start on a soft attack*.
- **Beat-align the duration.** At 120 BPM, 8 s = 4 bars and 16 s = 8 bars.
  Loops sound musical only when the loop length is a whole number of bars.
- **Lower `guidance_scale`** (10–12) gives a steadier texture that loops
  better than dramatic 15.
- For a **purely instrumental** loop, set `lyrics` to `"[instrumental]"` —
  ACE-Step treats that as a structure cue and skips vocal synthesis.

When `loop=true`, the prompt is also augmented with
`"seamless looping jingle, no intro, no outro"` to nudge the model away from
sweeping intros that would otherwise ruin the seam.

## Quality knobs and model alternatives

ACE-Step v1 (the model behind this API) is the **mid-tier** of what's
available for lyrics-to-song right now. If quality isn't where you need it,
here are the realistic options.

### Stay within ACE-Step (free, no swap)

In rough order of payoff:

| Knob               | Try                | Effect                                                |
| ------------------ | ------------------ | ----------------------------------------------------- |
| **Best-of-N**      | 3 seeds, pick best | The single biggest practical win — seed variance is large. |
| `infer_step`       | 100–120            | Cleaner vocals, modest extra cost.                    |
| `scheduler_type`   | `"heun"`           | Better quality than euler at ~2× steps cost.          |
| `guidance_scale`   | 10–12 (short clips) | Less "shouty", more musical.                          |
| Genre tags         | Specific & comma-rich | Bigger jump than people expect.                    |
| Lyric count        | Cut by ~25 %       | Model phrases what's left properly instead of slurring. |

### Other open-source models in the same weight class

- **DiffRhythm (~2 B)** — explicitly designed for lyrics→song, faster than
  ACE-Step, comparable size, fits 8 GB. Often clearer Japanese vocals than
  ACE-Step in side-by-side tests. Plug-compatible candidate for a `backend`
  switch.
- **MusicGen / Stable Audio Open** — *instrumental only*, will not sing
  lyrics. Useful if you ever want an instrumental bed alongside vocals.

### Heavier open-source

- **YuE (7 B)** — the strongest open lyrics→song model right now.
  Multilingual, very good Japanese pronunciation, full-song coherent
  structure. **Needs ≥ 16 GB VRAM**, so won't fit on an 8 GB card. Worth it
  on an RTX 4090 / A10G or rented GPU.

### Closed APIs (best vocal quality, paid)

- **Suno v4** and **Udio** are state-of-the-art for sung jingles. ~$10–25/mo
  for a few hundred generations, no GPU needed. If quality matters more than
  self-hosting, these will beat anything you can run locally on 8 GB.
- Plugging one in is a ~30-line change to `_run_pipeline` in `server.py` — it
  just becomes an HTTP call instead of a local diffusion call.

## Troubleshooting

### `device: cpu` in `/health`, or `NNPACK` warnings on startup

PyTorch was installed without CUDA support. Reinstall using the index URL
matching your driver:

```bash
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

(`cu118` / `cu121` / `cu126` / `cu128` also exist — the wheel just needs to be
≤ your driver's CUDA version.)

Verify:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
# expect: True 12.4
```

### `CUDA out of memory`

ACE-Step's transformer + DCAE + vocoder + text encoder sit right around the
8 GB ceiling. Turn on CPU offloading + overlapped decode and you'll fit
comfortably:

```bash
ACE_CPU_OFFLOAD=true ACE_OVERLAPPED_DECODE=true \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python server.py
```

If you still OOM, cap `duration` at ~20 s — the latent grid scales with audio
length and 60 s clips will not fit on 8 GB even with offloading.

### Japanese (or Chinese / Korean) lyrics are silent or garbled

- Make sure each language is on its **own line**. Mixing scripts on one line
  trips ACE-Step's per-line language detector.
- Anchor the **genre prompt** to that language (e.g. `"j-pop"`,
  `"japanese female vocal"`). Without that cue, the model defaults toward
  English phonemes.
- ACE-Step ships `fugashi` + `cutlet` (Japanese) and `pypinyin` (Chinese), so
  you do **not** need to provide romaji / pinyin — pasting kanji / kana /
  hangul as-is is the correct usage.

### First request after boot is slow

Weights load lazily inside the pipeline; the `lifespan` hook pre-loads them,
but `torch.compile` (if enabled with `ACE_TORCH_COMPILE=true`) only fuses on
the first real call.

### "Was running OK, now OOM"

Almost always one of:

- the new request asks for a longer `duration` (latent tensor grows with
  length), or
- allocator fragmentation across many requests — set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## License

[MIT](LICENSE). ACE-Step itself is Apache 2.0; see the
[upstream repository](https://github.com/ace-step/ACE-Step) for its terms.
