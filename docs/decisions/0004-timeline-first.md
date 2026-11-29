# 0004: Timeline first; spans are the way in

- **Status:** accepted; steps 0–2 done (2026-11-29), 3 and 4 open
- **Date:** 2026-11-29

## Context

ADR 0002 and 0003 turned every kernel into flame graph samples: per service
(`gpu_time`), per NVTX range (`nvtx_time`) and per span (`span_gpu_time`).
Using that on Argus (TensorRT, 8 video streams) showed the limit of that shape:

- A flame graph adds time up and drops *when* things ran. The questions people
  bring from Nsight Systems are about time: which stage runs when, what
  overlaps, where the GPU sits idle, what a stage waits for.
- Fitting more into the per-span flame graph (parent roll-up, CPU stages next
  to GPU kernels, grouped rows) made it harder to read: two clocks in one
  graph, a total longer than the request, 190 layer slivers.
- People already label their code with NVTX for Nsight. The labels are how
  they think about the app; the view should be built around them.

What only Warpspan has is the link from GPU work to the request (span) that
caused it, in production. That link is worth keeping, as a way into the data
rather than the container for it.

Measured on Argus (RTX 3070 laptop, 8 streams): about 20,000 kernels and
27,000 NVTX ranges a second, ~47,000 events a second. Kept forever that is
~160 GB a day for one process, so like Nsight we capture windows.

## Decision

### The view

A timeline of the whole process, like Nsight's:

- **Label rows:** one row per NVTX label path (with per-call numbers masked,
  as in `nvtx.mdx`: `decode s3 f#`, so per-frame labels don't make thousands
  of rows), nested by path: a row expands into the labels inside it. When
  several threads are in the same label at once (8 decode threads), the row
  has a sub-lane per thread.
- **GPU rows:** per device, context and stream (CUDA stream IDs are unique per
  context only), with every kernel at its real GPU start and end. Gaps are
  idle time *of this process*; another process or MPS client on the same GPU
  can be using it.
- **Flows:** an arrow from the CPU range a kernel was launched in to the kernel
  on its stream, as Nsight draws it.
- **Requests:** the span current on each thread is recorded, so a request's
  time and rows can be highlighted.

The first viewer is **Perfetto** (Google's open-source, Nsight-like trace
viewer that runs in the browser), self-hosted next to the stack and opened
from a link in Grafana, at the right time range. Perfetto has thread and
custom tracks, nested slices, flows and deep links (`visStart`, `visEnd`,
slice selection), so it shows this without frontend work. A **Grafana panel
plugin** with the same model is the goal once the data model is proven; no
existing Grafana panel draws a nested, zoomable timeline (state timeline is
flat, the traces panel is one row per span, the Gantt plugin is unmaintained).

### Capture and windows

- The library streams every kernel (as today) and every NVTX range: start,
  end, thread, label path. Kernel records add context, stream, and the launch
  thread and time (the CPU end of the flow arrow). Span changes on a thread
  are recorded with their time; bridges also report span end, so a request's
  duration is known.
- Range events are appended to a **per-thread buffer** on push and pop (no
  lock, no IO: one clock read, which push/pop already does, and a 48-byte
  write) and drained by the background thread. Budget: under 100 ns per
  push/pop pair, measured before this is on by default.
- The agent keeps a **rolling buffer** of raw events per process, capped per
  process and per node, oldest dropped first (~2.5 MB per second of Argus;
  default 10 s and 600,000 events per process, 1.2 million events per node).
- The agent keeps **windows** of the buffer:
  - periodic: 1 s every minute, a picture of normal operation;
  - triggered: around the slowest request of each interval and around any
    request over a latency threshold (not built yet), from the request's start to its end
    plus a margin. A trigger fires when the request ends, so the buffer must
    be longer than the slowest request worth catching; a request longer than
    the buffer gets a window of what is left, marked as cut.
  - Kernel records arrive up to a few seconds late (CUPTI buffers), so a
    window is written only once kernels up to its end have arrived.
  - Triggers are rate-limited: the slowest request of each 5 s period.
    Overlapping windows are not merged yet.
  - Events lost on the way (socket full) are recorded, and the viewer shows
    the gap.
- Why the buffer is in the agent and not the app: the app keeps no extra
  memory, nothing is lost if the app crashes, and the socket stays one-way.
  It costs ~1–2 MB/s of socket traffic per busy process, most of it
  discarded. To be revisited if that overhead is too high.

### Storage

- A window is written as a **Perfetto protobuf trace** (TrackEvent; compact,
  interned strings; ~2–4 MB per second of Argus, to be measured).
- Locally: files on a volume, size- and age-capped, served with the Perfetto
  UI from one origin.
- Kubernetes: agents upload windows to object storage (S3, GCS, MinIO), keyed
  by cluster, node, pod, process and time; a small gateway serves files and
  the UI behind the same ingress and auth as Grafana. Files are not served
  from the per-node agents (they vanish with the node, and Grafana would need
  per-node routes).
- **Index:** for each window the agent sends one small span to Tempo (service,
  process, start, end, trigger, the triggering trace and span, file URL).
  Grafana finds windows by time and service, and a trace links to its window.
- Rejected:
  - Tempo as the store: 5 MB per trace by default, 15 MB/s ingest; one
    window is about that size, and the trace view is one row per span.
  - Loki: an extra component for blobs that are always read whole.
  - ClickHouse: worth it only if events need querying across windows.

### Clocks

CUPTI stamps kernels with `CLOCK_REALTIME` on Linux, and GPU times are
interpolated from GPU clocks, so a kernel can appear slightly before its
launch; the viewer must tolerate that. NVTX ranges use `CLOCK_MONOTONIC`.
The library samples `cuptiGetTimestamp()` against `CLOCK_MONOTONIC`, back to
back (the narrowest of three reads), with every timeline message and at least
once a second (realtime can step), and sends the
offset; the agent converts. CUPTI's timestamp callback is not used: it is
global to the process, and kernel timestamps read as zero with it in CUDA
releases we ship images for.

### Flame graphs

Stay for totals over time (`gpu_time`, `nvtx_time`: "layout copies are 14% of
GPU time this week"). The per-span flame graph goes back to GPU only; CPU
stages are on the timeline, where time is on an axis.

## Steps

Done: the timeline thread and rings in the library, protocol v3, the agent's
buffer, windows (periodic and slowest request), gzipped Perfetto files, and
(steps 3 and 4 as revised below) a gateway and two Grafana plugins.

Revised steps 3 and 4 (2026-11-29). A Grafana text panel with an iframe
needed HTML sanitizing off and had browsers talk to agents directly; both
block adoption on a shared Grafana. A native timeline renderer would rebuild
Perfetto. Instead:

- `warpspan gateway` keeps the windows agents upload (`--timeline-push`) on
  one volume, and serves them and the Perfetto UI. Tokens for uploads and
  reads are optional. Object storage instead of a volume is future work.
- A Warpspan data source plugin lists and fetches windows through Grafana's
  data source proxy, so Grafana's login applies. A Warpspan timeline panel
  plugin frames the viewer from the gateway's `/embed` page (static code, no
  data; Grafana itself sends `X-Frame-Options: deny` and sandboxes proxied
  HTML, so the viewer can't come through Grafana) and posts each window to it.
  The plugins are plain AMD modules with no build step; they need
  `allow_loading_unsigned_plugins` until they are signed by Grafana.
- The index span in Tempo is not built; the data source lists windows from the
  gateway.

0. **Spike, offline:** the agent writes a few seconds of raw events to a file
   (`--dump-window`); a small converter turns it into a Perfetto trace that
   is opened by drag and drop. This checks the track model, label rows,
   flows, clock alignment and file sizes before any storage or Grafana work.
1. Range events and the new kernel fields in the library (protocol v3),
   with the overhead measured.
2. Rolling buffer, windows and triggers in the agent; Perfetto files on a
   volume; self-hosted UI and Grafana link; the index span.
3. Kubernetes: object storage and the gateway.
4. The Grafana panel plugin.

## Consequences

- Warpspan becomes "Nsight, always on, viewed from Grafana, with a link from
  every slow request".
- Protocol v3: range begin/end, span start/end with times, kernel context,
  stream and launch time, clock offset.
- `span_gpu_time` loses its CPU stage rows; ADR 0003's grouping still bounds
  what the per-span flame graph costs.
- NVTX labels and kernel names end up in files outside Grafana's auth unless
  the gateway sits behind it; hosted ui.perfetto.dev is not used.
- Not covered: work on NVDEC/NVENC (CUPTI doesn't trace it) and CPU function
  stacks (a CPU sampling profiler). Memcpy, memset, synchronisation and CUDA
  API call durations (what a stage waits for) are follow-ups.
- Per-process windows: a triggered window covers the process of the request;
  capturing the other GPU processes on the node at the same time (to explain
  contention) is a follow-up.
