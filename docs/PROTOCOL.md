# SHSNavi Bidirectional Protocol

Protocol version: `1`

## Envelope

```json
{
  "version": 1,
  "id": "optional-message-id",
  "type": "message.type",
  "timestamp": "RFC3339 UTC timestamp",
  "source": "android | vehicle_server",
  "data": {}
}
```

Unknown types and fields are forward-compatible and retained for debugging.

## Server -> Android

- `server.hello`
- `server.error` (including `ANDROID_ALREADY_CONNECTED` for a rejected newcomer)
- `command.request`
- `tts.audio_ready`
- arbitrary debug JSON

`command.request.data` contains a lifecycle `command_id`, action and params. The envelope `id` identifies the protocol message and must not be used as the command correlation ID.

## Android -> Server

- `client.hello`
- `client.heartbeat`
- `client.capabilities`
- `command.ack`
- `command.result`
- `navigation.state`
- `navigation.location`
- `navigation.voice_guide`
- telemetry / unknown messages

`command.ack.data.accepted=true` means accepted for execution, not completed. `accepted=false` may include an error. `command.result.data.status` is `ok` or `error`; result/error payloads are retained as received.

## Active Android connection

The first connected Android client remains active. Additional connections are rejected until it disconnects. The rejected socket may receive:

```json
{
  "version": 1,
  "type": "server.error",
  "timestamp": "RFC3339 UTC timestamp",
  "source": "vehicle_server",
  "data": {
    "code": "ANDROID_ALREADY_CONNECTED",
    "message": "Another Android device is already connected."
  }
}
```

The existing active connection, capabilities, and pending commands are not modified.

## Managed action contract

An Android client advertises only the actions it actually implements in `client.capabilities.data.actions`. v0.4 understands these typed service actions without hard-coding them into the generic command lifecycle:

```text
places.search
navigation.plan_route
navigation.start_guidance
navigation.stop_guidance
navigation.clear_route
navigation.get_state
```

`navigation.start_guidance` params use `route_session_id` and `route_id`. The default typed server call obtains both from the server-side current route. Android error objects such as `NOT_READY`, `BUSY`, and `SDK_ERROR` are propagated without renaming.

## Navigation telemetry

`navigation.location.data` remains independent debug telemetry. The canonical navigation snapshot is ingested from either `navigation.state.data` or a successful `navigation.get_state` response at `command.result.data.result`. Both inputs use the same Protocol v1 model and are associated with the active Android session.

The required snapshot fields are `mode` (`idle`, `route_planned`, or `guidance`) and `guidance_active`. Optional sections are `location`, `motion`, `road`, `destination`, `route`, `maneuver`, `safety`, and `lane`; route/session IDs remain top-level. Omitted keys remain omitted. Explicit `false`, numeric zero, empty arrays, and empty objects are retained and are never normalized to missing values. Original protocol envelopes continue through MessageStore, Debug WebSocket, and active NDJSON Capture unchanged.

## Navigation voice guidance events

`navigation.voice_guide` is transient Android-to-server telemetry, not a managed
command and not canonical navigation state. The server never responds with an ACK
or result, never replays the event after reconnect, and retains only a bounded
in-memory observation history.

The Protocol v1 envelope requires a unique `id`, an aware event `timestamp`,
`source: "android"`, and normalized common data including `voice_profile_id`,
`category`, `guidance_mode`, `voice_code`, and `voice_distance`. Known turn fields
are typed. Raw Kakao codes/names and future category/subtype fields are retained for
debugging without making server behavior depend on Kakao integer values.

Recent accepted events, server receive timestamps, and unmodified raw envelopes are
available from `GET /api/navigation/voice-events` and the Debug Console's
`VOICE EVENTS` tab. Every inbound envelope also remains visible through the normal
LOGS/RAW protocol and capture path.

After a voice event is accepted, the server may asynchronously generate speech and
send `tts.audio_ready`. This is a transient event, not a command response, and is sent
only to the same Android session that produced the source event.

```json
{
  "version": 1,
  "id": "tts-result-uuid",
  "type": "tts.audio_ready",
  "timestamp": "RFC3339 UTC timestamp",
  "source": "vehicle_server",
  "data": {
    "source_event_id": "voice-event-123",
    "situation_key": "maneuver.right.near",
    "voice_profile_id": "female_01",
    "requested_voice_profile_id": "female_01",
    "resolved_voice_profile_id": "female_01",
    "fallback_used": false,
    "text": "잠시 후 우회전하세요.",
    "audio_id": "audio-uuid",
    "format": "wav",
    "generation_ms": 842.5
  }
}
```

Android retrieves the binary WAV through `GET /api/tts/audio/{audio_id}`. Audio IDs
are temporary and can expire; they are not offline cache identifiers. Failed jobs do
not close the Android WebSocket and are not replayed after reconnection.
