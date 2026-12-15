# ScribeWatcher

@DESIGN.md

## Repo Quick Reference
- **Interactive system map:** `docs/system-map.html`
- **Ecosystem specs (`franc@pi-server`):** `~/pi-system/specs/scribewatcher-satellite.md`, `~/pi-system/specs/satellite-hub.md`, `~/pi-system/specs/design-docs.md`
- **Run test suite (no camera/GPU needed):**
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s tests -v
  ```
- **Hard invariants:**
  1. Never write camera frames/pixels to disk unless opt-in `RECORDING_ENABLED` or `SAVE_DEBUG_SNAPSHOTS` is explicitly enabled; never send pixels to `scribe-sink`; never record audio.
  2. Never log plaintext camera passwords, Reolink API tokens, or sink tokens (`redact_url()`).
  3. Never advance `sync_state.sink_last_pushed_id` without a 2xx response announcing `camera_observations` in `X-Scribe-Sink-Accepts` (except single-row `400`/`422` poison-pill quarantine); never prune unpushed rows; never enable `SinkPusher` under `--mock` or `--seed-demo`.
  4. Keep `observations.posture_score` raw for `scribe-sink` and `meta["smoothed_posture_score"]` for local UI/classification.
