# Capture library → agent protocol (v1)

`libwarpspan.so` sends data to the node agent over a **unix `SOCK_SEQPACKET` socket**
(default `/var/run/warpspan/warpspan.sock`, override with `WARPSPAN_SOCKET`).

- SEQPACKET keeps message boundaries: one `send()` is one message, delivered whole or not at all.
- The library sends with `MSG_DONTWAIT | MSG_NOSIGNAL`. When the socket is full it polls up to
  50 ms for the agent to drain it (on CUPTI's worker thread or the library's flush thread, never
  on a launching app thread), then drops the message and counts it. It never kills the app with
  `SIGPIPE`.
- One connection per process. A closed connection means the process exited.
- All integers are little-endian. Strings are `u16 length` + bytes (no terminator).
- Messages are at most 60 KiB; the agent rejects larger ones.

Source of truth: `capture/protocol.h` (C++) and `agent/wire` (Go). Change both together.

## Header (16 bytes, every message)

| offset | type | field |
|---|---|---|
| 0 | u32 | magic `0x4E505357` (`"WSPN"`) |
| 4 | u16 | version (`3`; the agent also accepts `1` and `2`, from older libraries) |
| 6 | u16 | type: `1` = Hello, `2` = Kernels, `3` = NvtxTimes, `4` = SpanParents, `5` = SpanNvtxTimes, `6` = Timeline, `7` = Control (agent → library) |
| 8 | u32 | payload length (bytes after the header) |
| 12 | u32 | pid of the sending process (in its own pid namespace) |

## Hello (type 1)

Sent once, right after connecting. The agent closes connections that send kernels first.

```
u32 count
count × (str16 key, str16 value)
```

Keys: `process.executable.name`, `host.name`, and, if set in the app's
environment at startup, `env.OTEL_SERVICE_NAME` and `env.OTEL_RESOURCE_ATTRIBUTES`.
The agent derives the OTel resource (`service.name` etc.) from these.

## Kernels (type 2)

A batch of completed kernel executions. Kernel names (mangled, at most 2048
bytes; the library truncates longer ones) and NVTX labels (at most 256 bytes)
share one string table; strings and label paths are interned per message. A
message with bytes after the last record is rejected.

```
u64 dropped_total     process lifetime total of records lost (CUPTI overflow, agent busy)
u32 string_count
u32 path_count
u32 record_count
string_count × str16
path_count × (u16 depth, depth × u32 string_index)   NVTX ranges open at launch, outermost first (depth 1..32)
record_count × 72-byte record (52 bytes in version 2, 48 in version 1):
```

| offset | type | field |
|---|---|---|
| 0 | u64 | GPU start, ns |
| 8 | u64 | GPU end, ns |
| 16 | u8[16] | trace_id (W3C byte order), zero if not linked |
| 32 | u8[8] | span_id, zero if not linked |
| 40 | u32 | name index into the string table |
| 44 | u32 | CUDA device id |
| 48 | u32 | path index, `0xFFFFFFFF` if launched outside any NVTX range |
| 52 | u32 | CUDA context id (version 3) |
| 56 | u32 | CUDA stream id |
| 60 | u32 | launching thread id |
| 64 | u64 | `CLOCK_MONOTONIC` at launch, ns (0 with `WARPSPAN_TIMELINE=0`) |

Version 1 (libraries before NVTX labels) has no `path_count`, no paths, and
48-byte records without the path index. The agent reads both.

Timestamps are CUPTI's. On the test machine (CUDA 13.4, Linux) they matched
Unix-epoch nanoseconds, but this has not been verified across driver versions.

## NvtxTimes (type 3)

Time spent inside NVTX ranges, sent about once a second by the library's
background thread for the label paths that had ranges end since the last
message. Strings and paths as in Kernels.

```
u32 string_count
u32 path_count
u32 record_count
string_count × str16
path_count × (u16 depth, depth × u32 string_index)
record_count × 20-byte record: u32 path_index | u64 ranges | u64 self_ns
```

`ranges` is how many ranges of that path ended; `self_ns` is their total
duration minus the time spent in ranges nested inside them on the same thread
(wall time on the CPU thread, whatever it did). Ranges still open are counted
when they end. If a message can't be sent, the library adds its counts back
and sends them a second later (at exit they are lost).

Agents before this message type close the connection on it, and the library
then reconnects every 2 s and loses kernels in between: upgrade the agent
before the library. Agents since skip message types they don't know.

## SpanParents (type 4)

Span -> parent links from `warpspan_span_parent`, sent about once a second.

```
u32 count
count × 32 bytes: u8 trace_id[16] | u8 span_id[8] | u8 parent_span_id[8]
```

## SpanNvtxTimes (type 5)

The stages of spans: NVTX ranges pushed and popped while a span was current
on their thread, directly inside it, with their whole duration. Same layout as
NvtxTimes, but each record is 44 bytes:

```
u8 trace_id[16] | u8 span_id[8] | u32 path_index | u64 ranges | u64 total_ns
```

## Timeline (type 6, version 3)

Every NVTX range and span change, for the timeline view, sent by the library's
timeline thread every 25 ms. Version 3 Kernels records also add
`u32 context_id | u32 stream_id | u32 launch_tid | u64 launch_ns` (72 bytes):
the CUDA context and stream, and the launching thread and its
`CLOCK_MONOTONIC` time at launch.

```
u64 mono_ns        CLOCK_MONOTONIC and
u64 gpu_clock_ns   CUPTI's clock, read back to back: kernel time t is at
                   t - gpu_clock_ns + mono_ns on the events' clock
u64 dropped_total  events lost (a thread's ring full, agent busy)
u32 string_count | u32 path_count | u32 event_count
strings and paths as in Kernels
event_count × 52 bytes: u32 tid | u32 kind | u32 path_index | u64 start_ns | u64 end_ns
                        | u8 trace_id[16] | u8 span_id[8]
```

Kind 1 is an NVTX range from `start_ns` to `end_ns` (`CLOCK_MONOTONIC`) on
thread `tid`, with the span current when it was pushed. Kind 2 is a span
change on thread `tid` at `start_ns` to `trace_id`/`span_id` (zero: no span);
its `path_index` is `0xFFFFFFFF`.
Kind 3 says the library stopped recording at `start_ns` (see Control): requests
still open then are over as far as the timeline knows. Kind 4 says it started
recording again at `start_ns`.

## Control (type 7, agent → library)

The only message the agent sends. Payload: `u32 flags`; bit 0 set means
record, clear means stay idle (launch hooks and CUPTI's kernel records off,
NVTX ranges only keep their stack). The agent sends one after a library's
Hello and whenever the answer changes. A library that reads it says so with
the Hello key `warpspan.control`; older libraries never read the socket and
record all the time. Until the first Control on a connection, and whenever no
agent is connected, the library records unless it was started with
`WARPSPAN_RECORD=triggered`. It reads the socket every 100 ms.

## Trust model

The socket is world-writable so that apps running as any user can connect. Any
local process (or any pod mounting the socket directory) can therefore send
records under any `service.name` or trace ID. The agent validates message
structure and sizes and limits what a client can make it hold: kernel names up
to 2048 bytes, a cap on samples per process per interval, at most 1024
connections. It does not check where the data came from. Treat the profiles as
being as trustworthy as the workloads on the node.
