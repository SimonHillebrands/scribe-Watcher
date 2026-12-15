# TODO & Known Issues

## Completed
- [x] **Prevent `--mock` / `--seed-demo` from pushing synthetic rows to `scribe-sink` (`scribewatcher/__main__.py`)** — `SinkPusher` is now disabled whenever `--mock` or `--seed-demo` is passed.
- [x] **Smooth local dashboard posture chart & debug snapshot HUD (`scribewatcher/db.py`, `scribewatcher/poller.py`)** — Local timeline/chart and HUD now prefer `meta["smoothed_posture_score"]` while the raw `posture_score` column stays intact for `scribe-sink`.
- [x] **Handle permanent 4xx poison-pill batches in `SinkPusher` (`scribewatcher/sink.py`)** — On `400`/`422`, isolates and quarantines only the rejected row(s) after logging so newer rows keep flowing; `401`/`403`/`429`/`5xx` still retry without moving the watermark. Also prunes expired pushed rows hourly even when idle.
- [x] **Scrub literal Tailscale IP from `.env.example`** — Replaced with `http://100.x.y.z:8082`.
- [x] **Fix hidden Task Scheduler restart sleep (`scripts/run-scribewatcher.cmd`)** — Replaced `timeout /t 10` (which exits immediately under `wscript`/Task Scheduler with no console stdin) with `ping -n 11 127.0.0.1 >nul` and added 5 MB `service.log` rotation.
- [x] **Respect `POLL_SOURCE=rtsp` in Dashboard `Test VLM (Live Camera)` (`scribewatcher/server.py`)** — Grabs a live frame via RTSP instead of hanging on the wedged HTTP `Snap` CGI.

## Open Decisions / Field Benchmarks
- [ ] **Decide whether NFC `events` (meds/supplements) should also sync to `scribe-sink`**
  - Currently only `observations` (`camera_observations`) are pushed; `events` stay in local SQLite only.
- [ ] **Benchmark `POLL_SOURCE=rtsp` sub-stream (`640×360`) accuracy vs. `main` stream (`2880×1616`)**
  - Verify whether phone detection (person-ROI zoomed pass) and `mouth_open_ratio` (head-ROI FaceMesh) retain acceptable accuracy on `h264Preview_01_sub`, or whether `POLL_RTSP_STREAM=h264Preview_01_main` is better.
