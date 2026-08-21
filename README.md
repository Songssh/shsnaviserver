# SHSNavi Vehicle Server v0.4

Windows 10/11 차량용 mini PC에서 SHSNavi Android 앱과 양방향 통신하는 FastAPI 서버다. Protocol v1 envelope를 유지하면서 managed command lifecycle, server-side navigation state, typed navigation services, PC camera preview, 임의 JSON 송신, capabilities, 양방향 Debug/Capture를 제공한다.

이번 버전에는 optional Qwen3-TTS online voice pipeline, 로컬 Ollama phrase generation, 독립적인 lane perception/correction pipeline이 포함된다. STT, server-side TTS cache, lane semantics/LDW, object detection, Android client 구현, DB, 인증, TLS 또는 cloud LLM 기능은 포함되지 않는다.

## Install and run

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

기본 camera/navigation 서버는 Qwen 없이 실행된다. 실제 Qwen voice cloning을 사용할
환경에서만 별도 optional runtime을 설치한다.

```powershell
python -m pip install -r requirements-tts.txt
```

SHSLane TorchScript artifact를 실행할 차량 CPU 환경에서만 별도 lane runtime을
설치한다. 모델이 없거나 이 optional dependency를 설치하지 않아도 서버와 원본 camera
stream은 정상 시작한다.

```powershell
python -m pip install -r requirements-lane.txt
```

CUDA를 사용할 Windows 장비에서는 해당 GPU/driver에 맞는 PyTorch CUDA wheel을 먼저
설치한다. FlashAttention은 필수 의존성으로 두지 않았으며, 기본 adapter는 CPU 또는
일반 CUDA attention으로 동작해 Windows에서 선택적 최적화 설치 실패가 서버 시작을
막지 않게 한다.

기본 bind 주소는 `0.0.0.0:8765`다.

```text
Dashboard:       http://localhost:8765/
Debug Console:   http://localhost:8765/debug
Legacy alias:    http://localhost:8765/control -> Debug Console
OpenAPI:         http://localhost:8765/docs
Android:         ws://<server-ip>:8765/ws/android
Browser debug:   ws://<server-ip>:8765/ws/debug
```

## Architecture

```text
Browser / REST / future STT-LLM
              |
              v
 PlacesService / NavigationService
              |
              v
       CommandManager
              |
              v
  AndroidSessionManager ----> Android SHSNavi
              ^                     |
              | command.ack/result  |
              +---------------------+

Android telemetry -> NavigationStateStore -> REST/Dashboard/Debug Console
All traffic     -> MessageStore -> /ws/debug + /api/debug/logs
                         +--> CaptureManager (while recording)

PC camera -> CameraManager capture thread -> latest raw BGR CameraFrame
                                      +----> original JPEG -> /api/camera/stream
                                      +----> LaneDetectionService -> overlay JPEG stream
                                      +----> VideoRecordingService -> bounded queue -> MP4 segments

navigation.voice_guide -> TtsCoordinator -> situation -> Ollama phrase (template fallback) + voice profile
                      -> lazy Qwen3-TTS -> temporary WAV -> tts.audio_ready
```

Only one Android session is active. The first connected Android remains active; additional connections receive `ANDROID_ALREADY_CONNECTED` and only the newcomer is closed. After the active client disconnects, a new client may connect normally. Every active Server -> Android send goes through `AndroidSessionManager.send_message()`; the manager serializes writes, supports an expected session ID, rejects missing or changed sessions, and cleans up a failed socket.

Main modules:

```text
shsnavi_server/app.py                  FastAPI pages and REST APIs
shsnavi_server/android/websocket.py    sessions, safe outbound send, WS handlers
shsnavi_server/command/manager.py      command state machine and correlation
shsnavi_server/command/models.py       PendingCommand and CommandState
shsnavi_server/services/               typed PlacesService / NavigationService
shsnavi_server/services/camera.py      one-camera capture, raw/JPEG fan-out
shsnavi_server/services/lane_detection.py latest-only lane worker/result/overlay cache
shsnavi_server/services/video_recording.py raw frame pump, bounded queue, MP4 sessions
shsnavi_server/perception/             detector, replaceable lane correction and renderer
shsnavi_server/state/                  session-scoped authoritative navigation state
shsnavi_server/core/connection_state.py device, health and capabilities
shsnavi_server/core/message_store.py   bounded bidirectional event buffer
shsnavi_server/core/capture.py         NDJSON capture lifecycle
shsnavi_server/protocol/messages.py    lossless JSON parsing
shsnavi_server/model_registry/         model discovery plus staged download worker
shsnavi_server/voice_registry/         read-only voice profile discovery and API
shsnavi_server/voice/                  situation, phrase, bounded worker, temp audio
shsnavi_server/services/qwen3_tts.py   lazy selectable Qwen3-TTS Base runtime adapter
shsnavi_server/services/ollama_llm.py  local Ollama HTTP client
shsnavi_server/web/                    Dashboard, Debug, Models, Voices and TTS Settings UI
tools/mock_android.py                  bidirectional development client
```

## Configuration

Project-root `config.yaml`:

```yaml
server:
  host: "0.0.0.0"
  port: 8765

protocol:
  version: 1

android:
  heartbeat_healthy_seconds: 10
  heartbeat_stale_seconds: 30

debug:
  memory_event_limit: 1000

logging:
  directory: "logs"
  max_file_mb: 10
  backup_count: 5

capture:
  directory: "captures"

recording:
  output_directory: "recordings"
  width: 1920
  height: 1080
  fps: 30
  codec: "mp4v"
  container: "mp4"
  segment_seconds: 300
  queue_size: 4

commands:
  ack_timeout_seconds: 3
  result_timeout_seconds: 20
  history_limit: 200

models:
  directory: "model_data"

voices:
  directory: "voice_data"

tts:
  model_id: "qwen3_tts_1_7b"
  device: "auto"
  temporary_directory: "runtime/tts"
  queue_size: 4
  history_limit: 100
  audio_ttl_seconds: 300
  max_audio_files: 50

lane_detection:
  enabled: false
  correction_enabled: false
  model_id: "shslane_tiny_v0"
  device: "cpu"
  overlay_opacity: 0.45

ollama:
  base_url: "http://127.0.0.1:11434"
  request_timeout_s: 60

llm:
  provider: "ollama"
  model: ""
```

Command timeout과 history 크기는 server policy이며 protocol version과 무관하다. 상대 경로는 선택한 config 파일 디렉터리를 기준으로 해석된다. `SHSNAVI_CONFIG` 환경 변수로 다른 YAML 파일을 선택할 수 있다.

## Bidirectional Protocol v1

공통 envelope는 그대로 유지된다.

```json
{
  "version": 1,
  "id": "optional-message-id",
  "type": "message.type",
  "timestamp": "2026-08-12T07:00:00.000Z",
  "source": "vehicle_server",
  "data": {}
}
```

`id`는 optional이다. unknown type/version/top-level field/data field는 Debug와 Capture에서 제거하지 않는다.

Server -> Android:

- `server.hello`
- `command.request`
- arbitrary debug JSON through the Raw Send API

Android -> Server:

- `client.hello`
- `client.heartbeat`
- `client.capabilities`
- `command.ack`
- `command.result`
- telemetry and unknown forward-compatible messages

Android는 연결할 때마다 새 session이 되며 capabilities는 `Not reported` 상태로 초기화된다. 다음 메시지를 받으면 action 목록과 수신 시각을 현재 session에 저장한다.

```json
{
  "version": 1,
  "type": "client.capabilities",
  "source": "android",
  "timestamp": "2026-08-12T07:00:00.000Z",
  "data": {
    "actions": [
      "places.search",
      "navigation.plan_route",
      "navigation.start_guidance",
      "navigation.stop_guidance",
      "navigation.clear_route",
      "navigation.get_state"
    ]
  }
}
```

## Managed Command mode

`POST /api/commands`는 lifecycle을 전부 관리한다.

```json
{
  "action": "places.search",
  "params": {
    "query": "서울역",
    "limit": 5,
    "present_ui": true
  }
}
```

서버는 별도의 protocol message `id`와 lifecycle `command_id`를 생성하고, pending command를 먼저 등록한 다음 `command.request`를 보낸다. 현재 session의 advertised capabilities에 action이 없으면 WebSocket으로 보내기 전에 `CLIENT_UNSUPPORTED_ACTION`을 반환한다. capabilities 자체가 아직 오지 않았다면 `CLIENT_CAPABILITIES_NOT_REPORTED`를 반환한다.

```json
{
  "version": 1,
  "id": "message-uuid",
  "type": "command.request",
  "timestamp": "2026-08-12T07:00:00.000Z",
  "source": "vehicle_server",
  "data": {
    "command_id": "command-uuid",
    "action": "places.search",
    "params": { "query": "서울역", "limit": 5, "present_ui": true }
  }
}
```

State:

```text
CREATED -> SENT -> ACKNOWLEDGED -> COMPLETED
                 +-> REJECTED
       +-> ACK_TIMEOUT
                      +-> RESULT_TIMEOUT
Any pending state    +-> CONNECTION_LOST
Android error result +-> FAILED
```

ACK는 접수 여부이고 completion이 아니다. Rejected ACK는 result를 기다리지 않는다. ACK와 result의 Android error object/code는 그대로 보존한다. Unknown, late, duplicate ACK/result는 traffic에는 남지만 state를 다시 변경하지 않는다. Disconnect 시 해당 session의 모든 pending command는 즉시 `CONNECTION_LOST`가 되며 자동 재전송하지 않는다.

성공 응답은 lifecycle과 raw ACK/result data를 포함한다.

```json
{
  "command_id": "command-uuid",
  "message_id": "message-uuid",
  "action": "places.search",
  "state": "COMPLETED",
  "acknowledged": true,
  "ack": { "command_id": "command-uuid", "accepted": true },
  "result": {
    "command_id": "command-uuid",
    "action": "places.search",
    "status": "ok",
    "result": { "places": [] }
  },
  "timing": { "ack_ms": 45.0, "total_ms": 832.0 }
}
```

Lifecycle 실패는 structured HTTP error를 반환하며 `detail.command`에 최종 command snapshot을 포함한다. 주요 status는 rejected `409`, connection lost `503`, timeout `504`, Android error result `502`다.

History는 DB 없이 bounded memory에 저장한다.

```text
GET /api/commands?limit=50
GET /api/commands/{command_id}
```

## Single Android policy

정책은 **first connected wins**다. 이미 active Android가 있을 때 새 연결에는 다음 error가 전달되고 newcomer만 닫힌다. 기존 session, capabilities, pending command와 socket에는 영향을 주지 않는다.

```json
{
  "version": 1,
  "type": "server.error",
  "source": "vehicle_server",
  "data": {
    "code": "ANDROID_ALREADY_CONNECTED",
    "message": "Another Android device is already connected."
  }
}
```

## Server-side navigation state

`NavigationStateStore`는 현재 Android session에 속한 세 snapshot을 관리한다.

- `LatestLocation`: `navigation.location`의 실제 `data`, server receive time, session ID
- `NavigationSnapshot`: Protocol v1 canonical snapshot model (`idle`, `route_planned`, `guidance`) with omission-preserving nested sections
- `NavigationStateSnapshot`: the canonical snapshot plus ingest source, server receive time, and Android session ID
- `CurrentRouteContext`: successful `navigation.plan_route`의 destination, route session/selected route IDs, routes, raw result, plan time, Android session ID

Plan success는 기존 route context를 교체하고 plan failure는 보존한다. Clear success와 active Android disconnect는 route context를 삭제한다. Stop guidance는 route preview가 남을 수 있으므로 route context를 보존한다. Disconnect 시 location/navigation snapshot도 함께 clear되어 다음 Android에 이전 state가 노출되지 않는다.

```text
GET /api/navigation/snapshot
```

`/control`과 Dashboard는 이 API의 snapshot만 표시한다. Route를 계획한 브라우저를 닫거나 reload해도 `CurrentRouteContext`가 server memory에 있으므로 기본 Start Guidance는 browser가 route IDs를 다시 전송하지 않고 동작한다.

## Typed service layer and REST API

`PlacesService`와 `NavigationService`는 protocol envelope를 숨기고 `CommandManager`를 재사용한다. 향후 LLM tool도 UI 없이 같은 Python interface를 호출할 수 있다.

```python
places = await places_service.search_places("서울역", limit=5, present_ui=False)
route = await navigation_service.plan_route(destination=places[0])
await navigation_service.start_guidance()
state = await navigation_service.get_state(refresh=True)
```

`start_guidance()`는 server의 current route를 사용하며 context가 없으면 Android로 보내기 전에 `NO_CURRENT_ROUTE`를 반환한다. Explicit `route_session_id`와 `route_id`는 advanced/debug 호출에서 둘을 함께 전달할 때만 사용한다.

Typed REST handlers also use these services rather than constructing commands directly:

```text
POST /api/places/search
POST /api/navigation/plan-route
POST /api/navigation/start-guidance
POST /api/navigation/stop-guidance
POST /api/navigation/clear-route
POST /api/navigation/state/refresh
GET  /api/navigation/snapshot
```

## Raw Send mode (development/debug only)

`POST /api/android/send` body는 JSON object다. object를 protocol-normalize하거나 unknown field를 제거하지 않고 active Android로 한 번 전송한다.

```json
{
  "version": 1,
  "type": "test.manual",
  "timestamp": "2026-08-12T07:20:00.000Z",
  "source": "vehicle_server",
  "data": { "message": "hello" },
  "unknown_future_field": true
}
```

성공:

```json
{
  "sent": true,
  "session_id": "active-session-id",
  "sent_at": "2026-08-12T07:20:00.010Z"
}
```

Raw mode와 Command mode는 의도적으로 분리되어 있다.

| | Command mode | Workbench exact mode | Raw mode |
|---|---|---|---|
| Endpoint | `POST /api/commands` | `POST /api/debug/commands` | `POST /api/android/send` |
| Envelope / IDs | Server generated | Preview object passed exactly | Caller supplied |
| Capability check | Yes | Yes | No |
| ACK/result correlation | Yes | Yes | No |
| Timeout / history | Yes | Yes | No |
| Purpose | Application command | Protocol inspection | Low-level protocol development |

Raw API에는 인증이 없으므로 trusted local development network에서만 사용한다.

## Protocol v1 Debug Console

Open `http://localhost:8765/debug`. The historical `/control` URL serves the same page for compatibility.

- `COMMAND`: capability-backed action registry, dynamic parameter forms, exact request preview, managed lifecycle result and related-log filtering
- `STATE`: observation-only Android, navigation, location and current route snapshot
- `LOGS`: structured, newest-first server-side filtering and 50-row pages with a raw detail inspector
- `RAW PROTOCOL`: explicit fire-and-forget validation-bypass path
- New live logs never change the page or force the viewport; older pages show a new-log counter instead
- `Ctrl/Cmd + Enter`, JSON copy, parameter reset and compact responsive layouts are supported

The Workbench refreshes command/message IDs and timestamp immediately before send, updates the preview, and passes that exact envelope to `/api/debug/commands`. Existing typed services still apply route/state side effects. The page reuses `/ws/debug` for live notifications and queries retained history through `/api/debug/logs`.

The Dashboard shows a compact server-side navigation snapshot plus capabilities and links into the unified console.

```text
Server -> Android
Android -> Server
Server internal
```

Every retained event keeps the original protocol message and adds queryable structured fields, for example:

```json
{
  "id": 142,
  "seq": 142,
  "timestamp": "2026-08-12T07:20:00.010Z",
  "level": "info",
  "kind": "message",
  "received_at": "2026-08-12T07:20:00.010Z",
  "direction": "server_to_android",
  "message_type": "command.request",
  "action": "places.search",
  "command_id": "...",
  "session_id": "...",
  "status": null,
  "latency_ms": null,
  "remote_ip": "192.168.0.31",
  "message": { "type": "command.request", "data": {} }
}
```

## Capture

Capture start/stop behavior and metadata remain compatible. While recording, `events.ndjson` now stores actual protocol traffic in both directions. A `command.request -> command.ack -> command.result` exchange can therefore be reconstructed. Server-only connection UI events remain outside the capture.

```text
GET  /api/capture/status
POST /api/capture/start
POST /api/capture/stop
```

Each line is flushed NDJSON; metadata finalization remains atomic and active capture is finalized on graceful shutdown.

## PC camera and MJPEG preview

`CameraManager` is a process-lifetime service stored in `FastAPI.application.state`.
Device selection creates one persistent OpenCV `VideoCapture`; a background thread
continuously reads it. Browser stream clients only wait for the shared cached JPEG and
never open the hardware themselves. The same capture thread separately retains the
latest raw OpenCV frame for future lane/vehicle perception.

On Windows enumeration probes DirectShow indices first and uses Media Foundation only
when DirectShow finds no frame-producing device. Every probe must successfully open and
read a frame. An active selected camera is not reopened during a refresh. The server uses
generic `Camera 0`, `Camera 1` labels because OpenCV does not expose a reliable friendly
name or hardware identifier, and Windows PnP list order is not assumed to match OpenCV
indices. API responses include the selected backend and index. Recovery keeps the selected
backend instead of guessing that the same numeric index identifies the same hardware in a
different Windows API.

Every persistent open must produce two valid frames in at most three initial reads, with at
least one read below the adaptive latency limit. A valid frame has a non-empty buffer and
positive dimensions; pixel brightness is deliberately not used because a genuinely dark
camera scene is valid. Open diagnostics log the reason, requested device/backend and format,
`isOpened()`, OpenCV's actual backend name, reported format/FPS/FOURCC, initial read
latencies, and time to first valid frame.

```text
GET  /api/camera/devices?refresh=false
GET  /api/camera/status
GET  /api/camera/settings
PUT  /api/camera/settings   {"width": 1920, "height": 1080, "fps": 30}
POST /api/camera/select   {"device_id": "dshow:0"}
POST /api/camera/stop
GET  /api/camera/stream
```

Example status:

```json
{
  "selected_device": {
    "id": "dshow:0",
    "name": "Camera 0",
    "index": 0,
    "backend": "dshow",
    "backend_name": "DirectShow"
  },
  "opened": true,
  "healthy": true,
  "recovering": false,
  "backend": "DSHOW",
  "fourcc": "MJPG",
  "width": 1920,
  "height": 1080,
  "reported_fps": 30.0,
  "actual_fps": 29.82,
  "measured_fps": 29.82,
  "capture_fps": 29.82,
  "settings": {
    "requested": {"width": 1920, "height": 1080, "fps": 60.0},
    "actual": {"width": 1920, "height": 1080, "fps": 30.0}
  },
  "generation": 3,
  "recovery_count": 1,
  "frame_sequence": 815,
  "last_frame_at": "2026-08-17T06:20:11.123Z",
  "last_frame_age_seconds": 0.018,
  "last_error": null
}
```

Runtime updates are serialized with camera select/stop/close, release the old capture
before reopening the same device, apply all three `CAP_PROP_*` values, validate initial frames,
and then read the properties back. Unsupported modes therefore remain successful with
different `requested` and `actual` values. If configuration fails, the manager attempts
to reopen the previous active mode. `settings.actual.fps` is the driver-reported active
camera setting; `measured_fps` is the server capture-loop rate (`actual_fps` remains its
backward-compatible alias and `capture_fps` is the explicit status name).

The capture thread declares its handle unhealthy after 10 consecutive invalid reads, three
consecutive reads above the adaptive latency limit (normally 500 ms for a reported 30 FPS
camera), or an eight-second capture rate below 10% of the reported FPS. It clears raw/JPEG
caches, increments camera generation, releases its own handle, and retries the same selected
device with 0.5, 1, 2, then 5 second bounded backoff. Every retry repeats initial-frame
validation before `healthy=true`. A failed initial selection still returns the existing 503
response, while the single camera worker continues recovery until the device becomes ready
or the user stops it. Shutdown sets that worker's stop event before waiting, so a retry cannot
reopen the camera during application teardown.

For a manual Windows backend comparison without changing production settings:

```powershell
.\.venv\Scripts\python.exe tools\camera_diagnostics.py --index 0 --backend all
.\.venv\Scripts\python.exe tools\camera_diagnostics.py --index 0 --backend all --width 1280 --height 720 --fps 30
```

The tool reports DSHOW and MSMF open state, actual backend, requested/reported media format,
FOURCC, read success/failure counts, read-latency samples, frame shapes, and measured FPS.

Perception code running in this process should retrieve, but not reopen, the camera:

```python
snapshot = app.state.camera_manager.get_latest_frame()
if snapshot is not None:
    raw_bgr_frame = snapshot.frame
    sequence = snapshot.sequence
    generation = snapshot.generation
```

The default call copies the frame to protect shared state. A high-throughput read-only
consumer can use `get_latest_frame(copy=False)` and must not mutate the returned array.
The lane worker uses `wait_for_frame(after_sequence=..., copy=False)`, which blocks on the
existing camera `Condition` and always returns only the newest snapshot rather than
building a backlog queue.

## Raw camera video recording

`VideoRecordingService` is an independent, read-only consumer of
`CameraManager.wait_for_frame()`. Its only image source is the raw BGR ndarray in
`CameraFrame.frame`; it never reads either MJPEG endpoint, a lane result, or a rendered
overlay. Lane detection, correction, overlay display, and browser stream selection therefore
cannot appear in saved video or change recording behavior. `CameraManager` remains the sole
owner of the physical `cv2.VideoCapture`.

```text
CameraManager.wait_for_frame(copy=False)
  -> timestamp/FPS frame pump
  -> bounded drop-oldest queue (default 4)
  -> writer thread: same-aspect downscale only
  -> OpenCV VideoWriter (mp4v in MP4)
```

The pump never resizes, encodes, or touches disk. It separately counts intentional FPS skips,
source sequence gaps from the latest-only camera API, and queue overflow. v1 never duplicates
or synthesizes frames. The writer permits native resolution or an even-dimension,
same-aspect-ratio downscale; upscale and aspect changes are rejected.

One REC start/stop interval is a session. Its default five-minute segments are also rotated
when camera generation changes or the camera disconnects. A disconnect finalizes the current
segment while recording intent remains active; the first recovered-generation frame starts a
new segment in the same session. Graceful stop and server shutdown stop the pump, drain the
small queue, close the writer, rename `.partial.mp4` to `.mp4`, and atomically finalize
metadata before lane and camera services close.

```text
recordings/YYYY-MM-DD/drive_YYYYMMDD_HHMMSS_mmm_<uuid>/
  metadata.json
  segment_000.mp4
  segment_001.partial.mp4   # only while active or retained after writer failure
```

```text
GET  /api/camera/recording/status
GET  /api/camera/recording/settings
PUT  /api/camera/recording/settings
POST /api/camera/recording/start
POST /api/camera/recording/stop
```

Recording settings cannot change during an active session. `/camera/view` exposes a compact
REC control plus one-second status polling and a separate, non-nested Recording settings form;
the output directory is read-only. Because `wait_for_frame()` is intentionally latest-only,
OS scheduling or an overloaded process can still cause source sequence gaps. Those gaps are
reported in metadata. A non-blocking CameraManager subscriber should only be considered later
if real-vehicle measurements show that this counter is significant.

## Lane perception and Camera View overlay

`LaneDetectionService` owns one dedicated inference thread. Detection and correction are server-global
and disabled by default. Enabling it lazy-loads and warms the model once; inference never runs on
the camera capture thread or FastAPI's shared request thread pool. If inference is slower
than capture, intermediate sequences are skipped. Camera generation changes invalidate
an in-flight result, and overlay rendering always combines the retained source frame with
its own mask or corrected geometry before one shared JPEG encode. Disabling detection unloads the runtime while
leaving the camera and raw MJPEG stream untouched. Status separates model load, warm-up,
preprocess, inference, postprocess, correction, overlay/JPEG, total processing, track count,
and steady-state FPS.

Correction is an optional layer between inference and rendering. `LaneCorrectionProcessor`
defines the replaceable `reset()` / `process(observation, frame_metadata)` contract, while
`PolynomialLaneCorrector` performs conservative morphology and component cleanup, sampled
center extraction, robust quadratic fitting, and short geometry-space tracking. It retains
track geometry, timestamps, confidence, age, matches, and misses—not binary-mask history.
Camera generation changes, detection OFF, and correction toggles clear temporal state.
Correction OFF retains the original boolean-mask render path exactly.

```text
GET /api/perception/lane/status
PUT /api/perception/lane/settings   {"enabled": true}
PUT /api/perception/lane/settings   {"correction_enabled": true}
GET /api/perception/lane/stream
```

`/camera/view` exposes Lane Detection and Lane Correction through the perception settings
API and stores only the Lane Overlay choice in browser `localStorage`. Overlay OFF
uses `/api/camera/stream`; Overlay ON switches to the lane stream only while a current
overlay is available, otherwise the view clearly falls back to the original stream.

The generic registry manifest and strict runtime contract are present at
`model_data/lane/shslane_tiny_v0/model.json` and `deployment.json`. Install the production
TorchScript artifact beside them:

```text
model_data/lane/shslane_tiny_v0/
  model.json
  shslane_tiny_v0.pt
  deployment.json
```

The supported `deployment.json` is strict and explicitly provides all inference
choices: `model`, `runtime`, input width/height/channels/color/dtype/layout/range,
`normalization`, `resize_mode` (and `letterbox_color` when applicable), `output_type`,
`activation`, `output_path`, `output_layout`, `output_channel` when applicable, output
width/height, and `threshold`. Supported input is 3-channel float32 NCHW on CPU; resize or
letterbox and direct/nested HW, NHW, NCHW, or NHWC outputs are handled exactly as declared.
An absent artifact/contract reports `model_missing`; an unsupported contract reports
`error` without affecting camera, Android, navigation, commands, TTS, or debug services.

## Model Registry and Models page

`http://localhost:8765/models` inventories `model.json` manifests under the configured
`models.directory`. The registry remains a read-only discovery component. A separate
worker downloads only manifest-authorized Hugging Face snapshots into
`runtime/model_downloads`, verifies the entrypoint, and then promotes the complete
snapshot into the model directory.

```text
GET /api/models
GET /api/models?type=lane
GET /api/models/{model_id}
POST /api/models/{model_id}/download
GET /api/models/downloads/{job_id}
```

Expected storage layout:

```text
model_data/<type>/<model-id>/model.json
```

Broken JSON, invalid manifests, and missing entrypoints remain visible as `invalid`
or `missing` records without preventing valid models from being discovered.
The registry's `available` status means that the manifest and representative entrypoint
file are present; it deliberately does not import a model runtime. The Models page labels
that state as `FILES AVAILABLE` and separately shows the configured lane model's deployment
contract result from `/api/perception/lane/status`.

The repository represents Qwen3-TTS 0.6B Base and 1.7B Base as independent `tts`
models. Their representative entrypoint is `model.safetensors`, and each manifest
authorizes its matching official Hugging Face Base repository. A model remains `missing`
until its snapshot is installed. Manifests without `download` metadata do not expose a
download action. Runtime selection remains separate from model inventory.

The same page shows Ollama availability, configured phrase model, installed models,
and non-blocking pull progress. Ollama owns its model store; no filesystem entrypoint is
invented for Ollama models.

```text
GET  /api/ollama/status
GET  /api/ollama/models
POST /api/ollama/models/pull
GET  /api/ollama/pulls/{job_id}
```

## Voice Profile Registry and Voices page

`http://localhost:8765/voices` is a separate read-only inventory of voice-cloning
reference profiles under `voices.directory`. A profile only describes its reference
audio and optional metadata; it is not a model and has no server-wide `active` state.

```text
GET /api/voices
GET /api/voices/{voice_id}
```

Expected storage layout:

```text
voice_data/<voice-id>/voice.json
voice_data/<voice-id>/reference.wav
```

Each `voice.json` includes `reference_audio`, optional matching `reference_text`, and
`language`. Audio + Text mode requires the transcript; Audio Only mode intentionally
ignores it.

The checked-in `default`, `female_01`, and `male_01` manifests intentionally have no
fake audio files, so they remain `missing` until real references are added. Registry
discovery itself still does not read audio or own a model runtime.

## Navigation voice to TTS pipeline

After `NavigationVoiceService` accepts a valid `navigation.voice_guide`, the WebSocket
handler performs a non-blocking bounded submit to `TtsCoordinator`. One worker resolves
a deterministic `{domain}.{action}.{timing}` situation and asks the configured Ollama
model for one short Korean phrase. Missing configuration, daemon/model unavailability,
timeouts, invalid output, and semantic validation failures use the existing template
generator, then voice-profile resolution and lazy Qwen3-TTS continue normally.

The runtime adapter supports the official 0.6B and 1.7B Base voice-clone calls. Audio +
Text passes `ref_audio`, `ref_text`, and `x_vector_only_mode=False`; Audio Only passes no
reference text and sets `x_vector_only_mode=True`. Import, app construction, registry
discovery, settings reads, and service construction never load Torch, Qwen, weights, or CUDA.
Missing dependencies, weights, CUDA, profiles, and per-job inference errors are retained
as failed job observations without stopping Android navigation or command handling.

Generated WAV files are short-lived delivery artifacts under `tts.temporary_directory`.
They are bounded, lazily TTL-cleaned, removed on shutdown, and never used as phrase/audio
cache or replayed to a later Android session.

```text
GET /api/tts/status
GET /api/tts/jobs?limit=50
GET /api/tts/audio/{audio_id}
```

Successful jobs send `tts.audio_ready` through the same session-safe outbound manager.
The payload correlates with the inbound event using `source_event_id` and includes the
situation key, generated text, phrase source, LLM timing/error, requested/resolved
profile, fallback flag, temporary audio ID, format, and TTS generation latency. Recent
jobs are also shown below the existing VOICE EVENTS list in `/debug`.

## Qwen3-TTS runtime settings and direct test

`http://localhost:8765/tts/settings` selects the installed Base model and clone mode,
shows selected versus loaded runtime state, and runs a serialized direct Test TTS without
creating a navigation event. The selection is atomically persisted in
`runtime/tts_settings.json`; `config.yaml` remains read-only. Model changes safely unload
the old runtime and lazy-load the new model on the next synthesis request. Test audio uses
the same bounded `TemporaryAudioStore` and audio endpoint as navigation output.

```text
GET  /api/tts/settings
PUT  /api/tts/settings
POST /api/tts/test
```

## Mock Android

```powershell
python tools/mock_android.py
```

The mock advertises all six v0.4 actions and implements `IDLE -> ROUTE_PLANNED -> GUIDANCE` navigation state transitions. It emits `navigation.location` and `navigation.state`, validates route/session IDs for Start Guidance, returns the canonical snapshot directly in `command.result.data.result`, preserves the route after Stop, and clears it after Clear Route. Unknown actions and invalid state transitions are rejected with protocol errors.

```powershell
python tools/mock_android.py --duration 10 --command-result-delay 0.25
```

## Tests

```powershell
python -m pytest -q
```

Tests use isolated, automatically cleaned per-test directories under `tests/runtime/`; production `captures/` and `logs/` are not used. Qwen tests use injected fake runtime loaders/backends and never load either multi-GB model. Camera tests inject a mock `VideoCapture` factory. Lane tests inject fake frames, detector/runtime, masks and JPEG encoding to verify latest-only scheduling, enable/disable, camera stop/reconfigure, stale generation rejection, error recovery, synchronized overlay fan-out and REST/UI behavior without a production model. Coverage also includes exact Workbench payload delivery, structured bounded history, newest-first pagination, filters, serialization fallback, query validation, typed REST/Python services, navigation lifecycle, bidirectional Debug/Capture, static console contracts and JavaScript syntax. `test_cpu_adas/` is not part of pytest discovery and is unchanged.

## Current endpoints

```text
GET  /
GET  /models
GET  /voices
GET  /tts/settings
GET  /debug
GET  /control
GET  /docs

GET  /api/status
GET  /api/models?type=lane
GET  /api/models/{model_id}
POST /api/models/{model_id}/download
GET  /api/models/downloads/{job_id}
GET  /api/ollama/status
GET  /api/ollama/models
POST /api/ollama/models/pull
GET  /api/ollama/pulls/{job_id}
GET  /api/voices
GET  /api/voices/{voice_id}
GET  /api/tts/status
GET  /api/tts/settings
PUT  /api/tts/settings
POST /api/tts/test
GET  /api/tts/jobs?limit=50
GET  /api/tts/audio/{audio_id}
GET  /api/camera/devices?refresh=false
GET  /api/camera/status
GET  /api/camera/settings
PUT  /api/camera/settings
POST /api/camera/select
POST /api/camera/stop
GET  /api/camera/stream
GET  /api/camera/recording/status
GET  /api/camera/recording/settings
PUT  /api/camera/recording/settings
POST /api/camera/recording/start
POST /api/camera/recording/stop
GET  /api/perception/lane/status
PUT  /api/perception/lane/settings
GET  /api/perception/lane/stream
GET  /api/messages?limit=100
GET  /api/debug/logs?page=1&limit=50&...
POST /api/commands
POST /api/debug/commands
GET  /api/commands?limit=50
GET  /api/commands/{command_id}
POST /api/android/send
POST /api/places/search
POST /api/navigation/plan-route
POST /api/navigation/start-guidance
POST /api/navigation/stop-guidance
POST /api/navigation/clear-route
POST /api/navigation/state/refresh
GET  /api/navigation/snapshot
GET  /api/capture/status
POST /api/capture/start
POST /api/capture/stop

WS   /ws/android
WS   /ws/debug
```

## Windows LAN notes

Use the mini PC IPv4 address in the Android app, allow trusted Private-network inbound TCP 8765 if Windows Firewall requires it, and do not use Android's own IP or `localhost`. The server has no TLS/authentication and must not be exposed to an untrusted network or the public internet.

## Next step

The server foundation now supports the intended future chain without requiring a browser:

```text
Microphone -> STT -> LLM -> PlacesService / NavigationService
           -> CommandManager -> Android SHSNavi -> Kakao SDK
```

STT/LLM orchestration and automatic place selection remain intentionally out of scope for v0.4.
