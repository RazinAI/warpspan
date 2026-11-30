# 0005: Recording on demand

## Context

Warpspan was always on: once injected, the library recorded for the life of
the process. Recording costs CPU time on every kernel launch (about 5 µs in a
loop of tiny kernels, which halved that loop's launch rate; nothing measurable
on a GPU-bound TensorRT pipeline). Teams that can't accept an unknown cost on
a latency-sensitive service need a way to keep it loaded but off, and to turn
it on when something is wrong, without restarting the service.

## Decision

- The library has two states, **recording** and **idle**. Idle keeps CUPTI
  subscribed with no callbacks and no activity kinds enabled; NVTX ranges and
  the current span are still tracked so a recording can start mid-request.
- The agent tells each library which state to be in, over the existing socket
  (Control, type 7: the first agent → library message). A library follows the
  agent it is connected to. `WARPSPAN_RECORD=triggered` only sets the state
  before the first Control and while no agent is connected.
- The agent has `--record=always|triggered`. In `triggered`, a recording is
  started for a set time (default 5 minutes, at most 1 hour) per service or
  for all, with `POST /api/record`, and ends by itself.
- Warpspan doesn't decide when to record. The endpoint accepts Grafana
  Alerting and Alertmanager webhooks as they are, so a team's existing alerts
  are the trigger.
- In a cluster the endpoint is on the gateway, the one address that exists;
  agents poll it every 2 seconds (the gateway can't reach agents).
- Starting a recording needs the gateway's upload token, because Grafana's
  data source proxy would add the read token to any viewer's request.

## Consequences

- Idle costs nothing measurable until a process's first recording. After one,
  about a fifth of the recording cost stays until the process restarts (172k,
  then 100k while recording, then about 148k launches a second in the
  tiny-kernel loop): CUPTI keeps part of its bookkeeping once kernel records
  were enabled, and unsubscribing doesn't remove it. Detaching with
  `cuptiFinalize` from a launch callback and subscribing again for the next
  recording should; not done yet, because it needs testing on every CUDA
  version we ship for.
- `always` stays the default, so existing setups don't change.
- In `triggered` mode nothing is recorded between triggers, and the request
  that fired an alert is never in the recording. It finds services that stay
  slow, not single slow requests.
- Recordings live in the gateway's memory and are lost when it restarts.
- A recording starts up to about 2 seconds after its trigger.
- Wire version stays 3: old agents ignore nothing new from the library except
  timeline event kind 3 (which they skip), and old libraries never read the
  socket, so they keep recording (the agent warns).
