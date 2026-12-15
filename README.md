# ScribeWatcher

A local, RAM-only desk productivity tracker and NFC medication logger.

ScribeWatcher polls a Reolink camera's HTTP snapshot endpoint every few seconds, runs local
computer vision (YOLOv8n + MediaPipe) **entirely in memory**, and stores only structured
metadata rows in SQLite — never pixels. It also accepts NFC-tag webhooks (MacroDroid, Tasker,
iOS Shortcuts, …) to log meds and supplements with duplicate-tap debounce, and serves a
single-page timeline dashboard.

## Privacy model

- **Snapshot frames live only in RAM.** They are fetched, decoded, analyzed, and discarded;
  only metadata (presence, activity, posture score, phone/drink flags, …) reaches disk.
- **No audio, ever.** The optional tuning recorder strips audio (`ffmpeg -an`).
- Two opt-in tuning features *do* write frames to disk, both off by default:
  `RECORDING_ENABLED` (RTSP segment recorder) and `SAVE_DEBUG_SNAPSHOTS` (annotated JPEGs).
  `/api/health` reports `ram_only` and a `frames_saved_to_disk` counter so you can verify.
- Camera credentials are redacted from all logs and error messages.

> **Network exposure:** the server binds `0.0.0.0:8765` by default so NFC phones on the LAN
> can reach `/event`. Several endpoints (including the live MJPEG viewer) are usable by anyone
> who can reach the port, so set `API_TOKEN`, bind to `127.0.0.1` if you don't need LAN access,
> or firewall the port. Don't expose it to the internet.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt  # or: pip install -e .[cv]

# Try it with no camera or ML weights: synthetic observations + sample day
python -m scribewatcher --mock --seed-demo

# Real camera: copy .env.example to .env, set CAMERA_HOST / CAMERA_USER / CAMERA_PASSWORD
python -m scribewatcher
```

Dashboard: <http://127.0.0.1:8765>

`requirements-core.txt` is enough for `--mock` and pure-VLM mode; `requirements.txt` adds the
local CV stack (ultralytics + mediapipe).

## Configuration

Everything is configured via environment variables / `.env` — see **`.env.example`** for the
full annotated list. The essentials:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CAMERA_HOST` / `CAMERA_USER` / `CAMERA_PASSWORD` | — | Reolink camera (HTTP snapshot API) |
| `ANALYZER_MODE` | `cv` | `cv`, `hybrid` (CV + periodic VLM), `vlm`, or `mock` |
| `POLL_INTERVAL_SECONDS` | `7.0` | Seconds between RAM-only polls |
| `DB_PATH` | `data/scribewatcher.db` | SQLite database (WAL mode) |
| `SERVER_HOST` / `SERVER_PORT` | `0.0.0.0` / `8765` | Dashboard + webhook bind address |
| `API_TOKEN` | *(blank)* | Shared secret; send via `X-API-Key` header |
| `EVENT_DEBOUNCE_SECONDS` | `300` | Ignore duplicate NFC taps within this window |
| `KNOWN_MEDS` | see `.env.example` | Quick buttons / checklist on the dashboard |
| `VLM_*` | see `.env.example` | Optional VLM enrichment: LM Studio, Ollama, OpenAI, Gemini, Anthropic |
| `SINK_URL` / `SINK_TOKEN` | *(blank)* | Push observations to scribe-sink over the tailnet (see below) |
| `SETTINGS_OVERRIDES_PATH` | `data/settings-overrides.json` | Where panel overrides of runtime switches persist |

### Runtime switches

`GET /api/settings` (open, read-only) lists the switches the panel may change without a
restart — `tuning` (= `SAVE_DEBUG_SNAPSHOTS`), `poll_interval_seconds` (3–60) and
`sink_push_interval_seconds` (30–900) — each with its effective `value` and `source`
(`default`, `.env`, or `panel`). `POST /api/settings` with
`{"action": "set", "key": ..., "value": ...}` or `{"action": "reset", "key": ...}` needs
`Authorization: Bearer $API_TOKEN` (503 while `API_TOKEN` is blank). Overrides persist to
`SETTINGS_OVERRIDES_PATH` and apply from the next poll / push.

## NFC / webhook med logging

Point an NFC automation (or curl) at `POST /event`:

```bash
curl -X POST http://<host>:8765/event \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <token-if-set>" \
  -d '{"name": "5mg pill", "source": "nfc"}'
```

JSON, form-encoded, and query-string payloads all work
(`/event?name=5mg%20pill` suits simple MacroDroid HTTP actions). A repeat tap of the same
name+category inside the debounce window returns `200 {"status": "debounced"}` instead of
creating a duplicate (`force: true` overrides). Category is inferred (`med` vs `supplement`)
unless given explicitly.

## CLI

```text
python -m scribewatcher                  # poller + dashboard server
    --mock                               # synthetic analyzer, no camera/weights needed
    --seed-demo                          # seed today with a realistic sample workday
    --no-poller                          # dashboard + webhook API only
    --poll-once                          # one RAM-only poll, print JSON, exit
    --test-vlm [--vlm-live|--vlm-image]  # plug-and-play VLM benchmark, exit
    --purge-recordings                   # delete all tuning videos/snapshots, exit
```

## API overview

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Timeline dashboard (single-file HTML) |
| `GET /api/health` | RAM-only status + frames-saved counter |
| `GET /api/status` | Poller/recorder/VLM state, latest observation |
| `GET /api/settings`, `POST /api/settings` | Runtime switches (POST needs Bearer `API_TOKEN`) |
| `POST /event` | Record med/supplement event (debounced) |
| `GET /api/events`, `DELETE /api/events/{id}` | List / delete events |
| `GET /api/timeline?date=YYYY-MM-DD&tz_offset=-300` | Segments, summary, posture series, events |
| `GET /api/export?format=csv` | Day export (CSV or JSON) |
| `GET /api/live.mjpeg` | On-demand live detector stream (RAM-only) |
| `GET /api/recordings`, `POST /api/recordings/purge`, `GET /media/...` | Tuning recordings |
| `POST /api/vlm/test` | One-shot VLM test against a snapshot |

## scribe-sink integration

When `SINK_URL` and `SINK_TOKEN` are set, a background pusher batches stored observations
(structured metadata only — pixels never leave the poller's RAM) to scribe-sink's
`POST /v1/batch` as a `camera_observations` array, making the sink the long-term system of
record: backups, trends, and derivations happen there. The local SQLite DB acts as an
outbox — rows are sent oldest-first above a persistent watermark that advances only when
the sink answers 2xx **and** names `camera_observations` in `X-Scribe-Sink-Accepts`
(a sink without PI-445 ignores unknown arrays, so the pusher probes and stays quiet until
the sink announces support). Pushed rows older than `SINK_RETENTION_DAYS` (default 14) are
pruned locally; unpushed rows are never pruned. Rows carry raw measurements (unsmoothed
posture, mouth ratio, detection flags) plus an analyzer version stamp; verdicts like the
activity label stay local, since the sink derives interpretation above raw data.

## Supervisor

`supervisor/` is a stdlib-only process supervisor (system Python 3.12, no venv) that owns
ScribeWatcher: it starts every `autostart` process in `supervisor/supervisor.toml`, relaunches
one that exits after 10 s (unless it was stopped through the API), and appends its output to
`data/service.log` (rotated at 5 MB).

```powershell
$env:SUPERVISOR_TOKEN = "<long random string>"   # unset = /status and /control answer 503
py -3.12 supervisor\run.py                         # binds SUPERVISOR_HOST:SUPERVISOR_PORT (127.0.0.1:8766)
```

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /` | open | Read-only status page (START/STOP/RESTART need the pasted token) |
| `GET /status` | Bearer | `{"processes": [{name, running, pid, since, restarts, exit_code}]}` |
| `POST /control` | Bearer | `{"name", "action": "start" \| "stop" \| "restart"}` → `{name, state, log}` |

The dashboard's STOP / RESTART keys call `http://<page host>:8766/control` directly, so the
supervisor must listen on the address you open the dashboard on. `scripts/run-supervisor.cmd`
(hidden via `run-supervisor-hidden.vbs`) is the Task Scheduler launcher; it replaces
`run-scribewatcher.cmd`, which must not run alongside it.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite (25 tests) covers the DB/timezone/debounce logic, server API + auth, posture math,
drinking detection geometry, recorder pruning/path-safety, and VLM parsing — no camera or GPU
required.
