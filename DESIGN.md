# ScribeWatcher — Service Design Doc

> **Status:** Drafted from the live implementation for Simon to review and own (per `pi-system/specs/design-docs.md`).
> **Interactive visual:** [docs/system-map.html](docs/system-map.html) (self-contained clickable SVG map of components, privacy boundary, and decision records).
> **Ecosystem specs (`pi-server`):** `~/pi-system/specs/scribewatcher-satellite.md` (sink integration & derivations) and `~/pi-system/specs/satellite-hub.md` (PI-451/452/453 supervisor & `/os/` control).

---

## 1. Goal & Service Boundary

ScribeWatcher is a **desktop edge satellite** of the Scribe ecosystem. It observes desk work habits from a dedicated Reolink camera on the Windows desktop (no software installed on the separate work laptop, work screen out of frame, audio disabled) and turns raw frames in RAM into structured, privacy-safe telemetry rows pushed to `scribe-sink`.

| Owned by ScribeWatcher (Desktop Edge) | Owned by `scribe-sink` / Pluto (Pi) |
| --- | --- |
| Camera frame acquisition (RTSP / HTTP Snap / SD backfill) | Long-term system of record & off-Pi backups |
| In-RAM CV & optional VLM feature extraction (pixels never leave desktop) | Derivations over raw rows (desk presence lane, posture trends) |
| Local SQLite outbox durability, retry/backoff, and rolling pruning | Cross-source correlation (phone telemetry, doses, time-use) |
| Local tuning UI (live annotated MJPEG, temporary recorder, VLM tester) | Nudges, notifications, and operator hub (`/os/`) |
| Local `/event` NFC med webhook with duplicate-tap debounce | Unified `/v1/doses` log (future forwarding target once tokens settle) |

---

## 2. Architecture & Privacy Boundary

The system has one hard boundary: **pixels exist only inside the RAM processing zone** (`camera.py`, `live.py`, `analyzers/`). Everything crossing out of that zone — into `data/scribewatcher.db`, over Tailscale to `scribe-sink`, or into logs — is **structured metadata only** (except when opt-in tuning flags `RECORDING_ENABLED` / `SAVE_DEBUG_SNAPSHOTS` are explicitly turned on).

```mermaid
flowchart LR
  subgraph Edge["Desktop (Windows · Ryzen 5 5600G + RX 6600)"]
    CAM["Reolink E1 Pro<br/>(no audio, screen out of frame)"]
    subgraph RAM["Strict RAM-Only Pixel Zone"]
      GRAB["Frame Capture<br/>RTSP sub-stream / HTTP Snap / SD Backfill"]
      CV["CVAnalyzer<br/>YOLOv8n + Person-ROI + MediaPipe 3D Pose + Head-ROI FaceMesh"]
      VLM["VLMAnalyzer (optional)<br/>LM Studio / Ollama / OpenAI / Gemini / Claude"]
      LIVE["Live MJPEG (/api/live.mjpeg)<br/>On-demand, 0% CPU when closed"]
    end
    POLL["TrackerPoller<br/>Raw posture + local median + talking streak"]
    DB[("SQLite WAL Outbox<br/>observations · events · sync_state")]
    SINKP["SinkPusher<br/>Accepts-probe · watermark · 4xx quarantine · 14d prune"]
    WEB["Starlette Server (:8765)<br/>Dashboard · /event · /api/*"]
    REC["Tuning Recorder (opt-in)<br/>ffmpeg -c:v copy -an · fMP4 · 7d/15GB cap"]
  end

  NFC["Android NTAG215<br/>Tasker / MacroDroid"]
  SINK[("scribe-sink (Pi · Tailnet)<br/>POST /v1/batch camera_observations")]

  CAM -->|"RTSP / HTTP JPEG"| GRAB
  CAM -.->|"RTSP (tuning only)"| REC
  CAM -.->|"RTSP (on-demand)"| LIVE
  GRAB -->|"BGR frame (RAM)"| CV
  GRAB -.->|"<=1024px JPEG (RAM)"| VLM
  CV -->|"ObservationResult (no pixels)"| POLL
  VLM -.->|"semantic JSON + drink_type"| POLL
  POLL -->|"raw row + smoothed meta"| DB
  NFC -->|"POST /event (debounced)"| WEB
  WEB <--> DB
  DB -->|"id > watermark"| SINKP
  SINKP -->|"HTTPS/Tailnet JSON metadata only"| SINK
```

---

## 3. Numbered Decision Records

Each decision states the choice, why, what breaks the alternative, and the unit test(s) that back it.

### `D-01` — Strict RAM-only frame processing by default; zero audio
- **Choice:** Fetch/grab frames into RAM, extract structured signals, immediately drop buffers (`del frame_bgr, jpeg_bytes`), and disable audio everywhere (`ffmpeg -an`, camera mic off). Report `ram_only` and `frames_saved_to_disk` on `/api/health`.
- **Why:** Work-laptop InfoSec and personal privacy require zero persistent video/image capture in steady-state operation.
- **What breaks the alternative:** Saving frames to disk or shipping snapshots to the Pi violates privacy constraints and creates unbounded storage/backup bloat on both hosts.
- **Backed by tests:**
  - `tests/test_analyzers.py::TestAnalyzersAndCamera::test_decode_jpeg_in_ram`
  - `tests/test_server.py::TestServerAPI::test_health_status_and_dashboard_html`

### `D-02` — Redact all camera credentials and session tokens from logs and errors
- **Choice:** `redact_url()` strips `password=...`, `token=...`, and `scheme://user:pass@` userinfo before any URL is logged or included in exceptions.
- **Why:** Camera passwords and Reolink API session tokens live in `.env` and must never leak into `data/service.log`, terminal output, or `/api/status`.
- **What breaks the alternative:** Logging raw HTTP/RTSP URLs dumps plaintext credentials into unattended service logs and dashboard error badges.
- **Backed by tests:**
  - `tests/test_analyzers.py::TestAnalyzersAndCamera::test_redact_url_hides_password`
  - `tests/test_recorder.py::TestRecorderAndTuning::test_rtsp_url_redaction`
  - `tests/test_backfill.py::TestBackfill::test_redact_url_hides_reolink_token`

### `D-03` — Support RTSP sub-stream polling (`POLL_SOURCE=rtsp`) alongside HTTP Snap CGI
- **Choice:** Poller can pull frames from either HTTP `Snap` (`snapshot`, default) or a persistent zero-lag RTSP grabber (`rtsp`, default `h264Preview_01_sub`), tearing down and reconnecting if no frame arrives within 8s.
- **Why:** The E1 Pro firmware periodically wedges on authenticated HTTP `Snap` requests (even across reboots) while RTSP stays healthy and uses less camera CPU.
- **What breaks the alternative:** Relying solely on HTTP `Snap` causes silent multi-hour outages whenever camera HTTP CGI hangs.
- **Backed by tests:**
  - `tests/test_poller_rtsp.py::RtspPollSourceTests::test_poll_once_stores_a_row_from_an_rtsp_frame`
  - `tests/test_poller_rtsp.py::RtspPollSourceTests::test_dead_stream_raises_and_tears_down_for_reconnect`
  - `tests/test_poller_rtsp.py::RtspPollSourceTests::test_env_choice_rejects_unknown_source`

### `D-04` — CPU-first CV with 3D world-landmark posture, ROI zooms, and active-sip geometry
- **Choice:** Run YOLOv8n + MediaPipe Pose & FaceMesh on CPU (~90–170 ms/frame on Ryzen 5 5600G):
  - Compute posture from MediaPipe's camera-angle-independent 3D `pose_world_landmarks` (guarding 2D shoulder-tilt fallback when side-view `sdx < 0.08`), with a person-ROI Pose fallback.
  - Crop a padded `head_roi` before FaceMesh so `mouth_open_ratio` works across a desk.
  - Run a padded person-ROI zoomed YOLO pass for small objects (`cell_phone`, `cup`, `bottle`, `wine_glass`), filter `cup_detected` to the person/desk zone, and flag `drinking_detected` only when a container overlaps the head/chin zone or a raised wrist.
- **Why:** Avoids Windows AMD ROCm friction on the RX 6600 (<2% average CPU at 7s polling) while fixing side-angle posture collapse, missed distant faces, and stationary background bottles.
- **What breaks the alternative:** Full-frame-only 2D heuristics collapse posture to `0.0` from side angles, miss distant faces/phones, and fire `cup_detected=1` on 100% of frames whenever a bottle sits on a shelf.
- **Backed by tests:**
  - `tests/test_analyzers.py::TestAnalyzersAndCamera::test_posture_side_angle_does_not_explode_and_3d_world_slouch`
  - `tests/test_analyzers.py::TestAnalyzersAndCamera::test_active_drinking_vs_background_bottle`
  - `tests/test_analyzers.py::TestAnalyzersAndCamera::test_mouth_open_ratio`
  - `tests/test_recorder.py::TestRecorderAndTuning::test_head_roi_computation`

### `D-05` — Store raw measurements in DB; keep smoothing and verdicts local
- **Choice:** Store raw unsmoothed `posture_score` in `observations.posture_score` (for `scribe-sink`) and keep the 3-frame median in `meta["smoothed_posture_score"]` for local activity classification, HUD, `/api/status`, and the local dashboard chart. Activity verdicts (`working`, `meeting`, `phone`, `idle`, `away`) stay local and are not sent to `scribe-sink`.
- **Why:** `scribe-sink` is the system of record and derives interpretations above raw telemetry, so improved smoothing or classification rules can be replayed historically without re-capturing data.
- **What breaks the alternative:** Storing only pre-smoothed scores or shipping local verdicts locks sink derivations to whatever heuristic ran at capture time.
- **Backed by tests:**
  - `tests/test_analyzers.py::TestAnalyzersAndCamera::test_poller_posture_median_suppresses_single_frame_spike`
  - `tests/test_db.py::TestDatabase::test_timeline_prefers_smoothed_posture_over_raw_column`
  - `tests/test_sink_push.py::TestSinkPusher::test_serialization_matches_contract`

### `D-06` — Provider-agnostic plug-and-play VLM client (local & frontier)
- **Choice:** `VLMAnalyzer` speaks both OpenAI-compatible `/chat/completions` (LM Studio on RX 6600 Vulkan, Ollama, OpenAI, Gemini, OpenRouter) with `VLM_MODEL=auto` discovery and native Anthropic `/v1/messages`, downscaling frames in RAM to `VLM_MAX_IMAGE_WIDTH` (1024px) and normalizing output to a strict JSON schema including `drink_type` and `drinking_now`.
- **Why:** Enables zero-code swapping and side-by-side benchmarking (`--test-vlm` and `/api/vlm/test`) between local 8B models (e.g. Qwen2.5-VL in LM Studio) and cloud frontier models while keeping full-size frames off the wire.
- **What breaks the alternative:** Hardcoding one vendor SDK prevents benchmarking or staying local-only on the isolated intranet.
- **Backed by tests:**
  - `tests/test_vlm.py::TestVLMAnalyzer::test_prepare_jpeg_downscales_wide_frames`
  - `tests/test_vlm.py::TestVLMAnalyzer::test_normalize_vlm_output_and_prompt_guide`
  - `tests/test_vlm.py::TestVLMAnalyzer::test_openai_compat_auto_model_discovery_and_json`
  - `tests/test_vlm.py::TestVLMAnalyzer::test_anthropic_native_provider`

### `D-07` — Flat `envelope + metrics` PI-445 sink contract
- **Choice:** Serialize each row as `{ts_ms, source, analyzer, metrics}` where every measurement lives at the same level in `metrics`; untaken measurements are absent keys (never `null`); non-finite floats are omitted; `source` is normalized to `^[a-z][a-z0-9_]{0,39}$`; strings are constrained tokens.
- **Why:** Adding a new measurement (e.g. `drink_type` or future sensor keys) requires zero sink schema migrations or arbitrary column promotions.
- **What breaks the alternative:** Two-tier schemas (privileged columns + `extras`) create arbitrary first-mover boundaries; unnormalized `source` strings or `NaN`/`null` values cause the sink to reject the entire batch.
- **Backed by tests:**
  - `tests/test_sink_push.py::TestSinkPusher::test_serialization_matches_contract`
  - `tests/test_sink_push.py::TestSinkPusher::test_untaken_measurements_are_absent_keys`
  - `tests/test_sink_push.py::TestSinkPusher::test_source_forced_into_sink_pattern`

### `D-08` — Deploy-order-safe outbox push with `X-Scribe-Sink-Accepts` gating & 4xx quarantine
- **Choice:** Probe `/v1/batch` with an empty array and advance `sync_state.sink_last_pushed_id` only after a 2xx response announcing `camera_observations` in `X-Scribe-Sink-Accepts`. Retry `401`/`403`/`429`/`5xx`/network errors with exponential backoff (up to 15 min) without moving the watermark. On `400`/`422`, isolate rows one-by-one so valid rows push and only the permanently rejected row is logged and quarantined.
- **Why:** Prevents silent data loss against older/rolled-back sinks (which ignore unknown keys and return 204) while ensuring a single malformed row can never deadlock the outbox indefinitely.
- **What breaks the alternative:** Advancing on any 2xx loses rows during deploy skew; retrying `400`/`422` batches forever stalls all newer observations behind one poison pill.
- **Backed by tests:**
  - `tests/test_sink_push.py::TestSinkPusher::test_old_sink_without_accepts_header_gets_no_rows`
  - `tests/test_sink_push.py::TestSinkPusher::test_push_advances_watermark_only_on_accepted_2xx`
  - `tests/test_sink_push.py::TestSinkPusher::test_server_error_does_not_advance_watermark`
  - `tests/test_sink_push.py::TestSinkPusher::test_422_poison_pill_isolated_without_blocking_valid_rows`
  - `tests/test_sink_push.py::TestSinkPusher::test_401_auth_error_does_not_quarantine_or_advance_watermark`

### `D-09` — Local SQLite is a rolling 14-day outbox; mock/demo never push
- **Choice:** Prune local observations only when `id <= watermark` AND `ts < now - SINK_RETENTION_DAYS` (14d default), running after pushes and hourly when idle. Disable `SinkPusher` completely whenever `--mock` or `--seed-demo` is passed.
- **Why:** Bounds desktop disk footprint while guaranteeing zero data loss across multi-day tailnet/Pi outages, and prevents synthetic test runs from polluting production sink data.
- **What breaks the alternative:** Time-only pruning drops unpushed rows during outages; leaving `SinkPusher` active in `--mock`/`--seed-demo` contaminates real analytics.
- **Backed by tests:**
  - `tests/test_sink_push.py::TestSinkPusher::test_prune_deletes_only_pushed_and_old`
  - `tests/test_sink_push.py::TestSinkPusher::test_disabled_without_config`

### `D-10` — Duplicate-tap debounced `/event` NFC webhook with optional auth
- **Choice:** `POST /event` accepts JSON, form, or query payloads (`name`/`med`/`item`), infers `med` vs. `supplement`, returns HTTP `200 {"status": "debounced", "duplicate": true}` on repeat taps within `EVENT_DEBOUNCE_SECONDS` (300s) unless `force=true`, and checks `API_TOKEN` (`X-API-Key` / Bearer / `?token=`) when configured.
- **Why:** Android NFC taps frequently double-fire; returning `200` keeps Tasker/MacroDroid from retrying or showing error toasts while preventing duplicate med records.
- **What breaks the alternative:** Returning 4xx on duplicate taps causes automation retries; no debounce inflates logged doses.
- **Backed by tests:**
  - `tests/test_db.py::TestDatabase::test_event_debounce_and_force`
  - `tests/test_server.py::TestServerAPI::test_nfc_event_endpoint_and_debounce`
  - `tests/test_server.py::TestServerAPI::test_api_token_protection`

### `D-11` — Opt-in tuning mode with fragmented MP4, multi-axis caps, and path-safe media
- **Choice:** When explicitly enabled, record audio-free fragmented MP4 (`ffmpeg -c:v copy -an -movflags +frag_keyframe+empty_moov+default_base_moof`) with 10s RTSP timeout + 30s stall watchdog, enforce 3 rolling caps (`RECORDING_RETENTION_DAYS`, `RECORDING_MAX_GB`, `SNAPSHOT_MAX_COUNT`), switch the dashboard badge to amber `TUNING MODE`, and validate `/media/{rel_path}` with `Path.resolve().relative_to(base_dir)`.
- **Why:** Allows live visual tuning and scrubbing even on in-progress chunks without exhausting SSD space, misrepresenting privacy state, or exposing arbitrary files.
- **What breaks the alternative:** Non-fragmented `faststart` MP4s cannot be played while recording and corrupt on crash; missing size/count caps can consume 200+ GB/week at 5 MP; unvalidated media paths risk traversal.
- **Backed by tests:**
  - `tests/test_recorder.py::TestRecorderAndTuning::test_snapshot_save_prune_and_purge`
  - `tests/test_recorder.py::TestRecorderAndTuning::test_media_endpoint_and_path_traversal_blocked`

### `D-12` — Idempotent gap-only backfill from Reolink SD card or local clips
- **Choice:** `--backfill-reolink` (Reolink HTTP `Login`/`Search`/`Download`/`Logout`) and `--backfill-dir` share `BackfillEngine`, which preloads existing observation timestamps, skips covered timestamps and already-covered remote clips, deletes temp MP4s immediately after each clip, and writes `meta["backfilled"] = true` rows with `id > watermark` so `SinkPusher` syncs recovered windows automatically.
- **Why:** Lets missed windows be recovered cleanly without duplicating already-captured periods or keeping video files on disk.
- **What breaks the alternative:** Blindly replaying clips creates duplicate rows in SQLite and `scribe-sink`, and downloading already-covered clips wastes Wi-Fi/time.
- **Backed by tests:**
  - `tests/test_backfill.py::TestBackfill::test_local_dir_backfill_is_idempotent_and_preserves_raw_posture`
  - `tests/test_backfill.py::TestBackfill::test_reolink_sd_http_client_search_download_and_skip_covered`

### `D-13` — Laptop work is detected by the object, not head pose; scene_delta is the keyframe primitive
- **Choice:** Record `laptop_detected`/`laptop_conf` from the full-frame YOLO pass (`LAPTOP_CONFIDENCE`, default 0.30) and `scene_delta` (mean abs pixel diff vs the previous poll frame, 160×90 grayscale, 0..1, computed by the poller). Laptop-vs-desktop classification stays a sink-side derivation thresholding a windowed `laptop_detected` rate (measured 2026-12-15: 42% of frames during laptop work vs ~0% at the desktop); `scene_delta` spikes on lid open/close and can later gate VLM keyframe evaluation.
- **Why:** A monitor sits behind the laptop, so head yaw/pitch cannot separate the two modes; the open lid occluding the right of frame is the real signal.
- **What breaks the alternative:** Head-pose thresholds misclassify all second-monitor desktop work as laptop work; per-frame laptop detection alone is too noisy (0.40 median conf) without windowed aggregation.
- **Backed by tests:**
  - `tests/test_sink_push.py::TestSinkPusher::test_laptop_and_scene_delta_metrics`

### `D-14` — Tuning clips compress in place to width-capped HEVC after a few hours
- **Choice:** The recorder's prune loop re-encodes clips older than `RECORDING_COMPRESS_AFTER_HOURS` (0 = off) to `RECORDING_COMPRESS_WIDTH` HEVC via `hevc_amf` (GPU) with `libx265` fallback, keeping each clip's name and mtime; clips already at or below the target width are skipped, making the pass idempotent. Recordings live on the large drive (`RECORDING_DIR=E:/scribewatcher/recordings`, 120 GB cap).
- **Why:** Stream-copied main-stream clips run ~31 GB/day and exhausted the 15 GB cap by mid-morning; compressed ~5 GB/day holds weeks of tuning footage for review.
- **What breaks the alternative:** Raising only the cap fills the system drive (43 GB free); recording the sub-stream instead loses the detail tuning review exists for.
- **Backed by tests:**
  - `tests/test_recorder.py::TestRecorderAndTuning::test_compress_pass_targets_only_old_wide_clips_and_keeps_mtime`

## 4. Contract Surfaces

### Local SQLite Schema (`data/scribewatcher.db`, WAL mode)
- `observations`: `id`, `ts` (UTC ISO-8601 `YYYY-MM-DDTHH:MM:SSZ`), `source`, `presence`, `activity`, `confidence`, `posture_score` *(raw)*, `slouch_angle`, `head_yaw`, `head_pitch`, `phone_detected`, `cup_detected`, `laptop_detected`, `laptop_conf`, `scene_delta`, `drinking_detected`, `talking_proxy`, `mouth_open_ratio`, `person_count`, `inference_ms`, `analyzer`, `vlm_json`, `meta_json`.
- `events`: `id`, `ts`, `category` (`med`|`supplement`|...), `name`, `source`, `notes`, `meta_json`.
- `sync_state`: `key` (`sink_last_pushed_id`), `value`.

### `scribe-sink` Outbound Payload (`POST {SINK_URL}/v1/batch`)
```json
{
  "camera_observations": [
    {
      "ts_ms": 1797129153000,
      "source": "desk_cam",
      "analyzer": "cv scribewatcher-0.1.0",
      "metrics": {
        "person_count": 1,
        "phone_detected": false,
        "cup_detected": true,
        "drinking_detected": false,
        "talking_proxy": false,
        "presence_confidence": 0.84,
        "posture_score": 86.2,
        "slouch_angle": 11.4,
        "head_yaw": -2.1,
        "head_pitch": 4.3,
        "mouth_open_ratio": 0.05,
        "laptop_detected": true,
        "laptop_conf": 0.42,
        "scene_delta": 0.0317,
        "inference_ms": 96.4
      }
    }
  ]
}
```

### HTTP Routes (`:8765`, bind to Tailscale IP `SERVER_HOST=100.108.85.11` in production)
- `GET /` — Single-file offline timeline dashboard + tuning/VLM inspector
- `GET /api/health` — `{ok, ram_only, recording_enabled, save_debug_snapshots, frames_saved_to_disk}`
- `GET /api/status` — `{ram_only, poller, recorder, sink, vlm, latest_observation, known_meds, event_debounce_seconds}`
- `POST /event` — Debounced NFC/manual event logger (`201 recorded` | `200 debounced`)
- `GET /api/events`, `DELETE /api/events/{id}` — Event queries & deletion
- `GET /api/timeline?date=YYYY-MM-DD&tz_offset=-300` — Local-day segments, KPIs, smoothed posture series, events
- `GET /api/export?date=YYYY-MM-DD&format=csv|json` — Raw day export
- `GET /api/live.mjpeg?stream=main|sub&min_conf=0.25&all_classes=1` — On-demand RAM-only annotated stream
- `GET /api/recordings`, `POST /api/recordings/purge`, `GET /media/{rel_path}` — Tuning media management
- `POST /api/vlm/test` — One-shot plug-and-play VLM test (live RTSP/Snap or saved snapshot)
- *(Upcoming — PI-451 in `satellite-hub.md`)*: `GET/POST /api/settings` + desktop `supervisor/` on `:8766`.

---

## 5. Runtime & Operational Notes
- **Autostart (Phase 1):** Windows Task Scheduler runs `scripts/run-scribewatcher-hidden.vbs` → `scripts/run-scribewatcher.cmd` at logon (checks `:8765`, rotates `data/service.log` at 5 MB, restarts after 10s via `ping -n 11 127.0.0.1 >nul` since `timeout` fails without console stdin). Will hand off to the stdlib `supervisor/` in PI-451.
- **Verification:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` (43 tests, no camera or GPU required).
