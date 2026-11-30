// Wire format between libwarpspan.so and the agent. See docs/protocol.md.
// Must stay in sync with agent/wire.
#pragma once

#include <cstddef>
#include <cstdint>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "warpspan wire format is little-endian; big-endian hosts are not supported"
#endif

namespace warpspan::wire {

constexpr uint32_t kMagic = 0x4E505357;  // bytes "WSPN"
constexpr uint16_t kVersion = 3;  // the agent also accepts 1 (no NVTX labels) and 2 (no timeline fields)

enum MessageType : uint16_t {
  kHello = 1,    // process metadata, sent once per connection
  kKernels = 2,  // batch of kernel executions
  kNvtxTimes = 3,  // time spent inside NVTX ranges since the last message
  kSpanParents = 4,  // span -> parent span, from the bridges
  kSpanNvtxTimes = 5,  // NVTX range times per span
  kTimeline = 6,       // every NVTX range and span switch, for the timeline (version 3)
  kControl = 7,        // agent -> library: record or stay idle
};

// Control payload (the only message the agent sends): u32 flags.
constexpr size_t kControlSize = 4;
constexpr uint32_t kControlRecord = 1;  // bit 0: record; clear: stay idle
// A library that reads Control messages says so with this Hello key.
constexpr char kHelloControlKey[] = "warpspan.control";

// Every message (one SOCK_SEQPACKET datagram):
//   u32 magic | u16 version | u16 type | u32 payload_len | u32 pid
constexpr size_t kHeaderSize = 16;

// Keep messages well below the default unix socket buffer (~208 KiB).
constexpr size_t kMaxMessage = 60 * 1024;

// Kernels payload (version 2):
//   u64 dropped_total | u32 string_count | u32 path_count | u32 record_count
//   string_count x (u16 len | bytes)              kernel names and NVTX labels
//   path_count x (u16 depth | depth x u32 string_index)   NVTX ranges, outermost first
//   record_count x record:
//     u64 start_ns | u64 end_ns | u8 trace_id[16] | u8 span_id[8] | u32 name_index | u32 device_id
//     | u32 path_index (kNoPath: launched outside any NVTX range)
//     version 3 adds: | u32 context_id | u32 stream_id | u32 launch_tid | u64 launch_ns
//     launch_ns is CLOCK_MONOTONIC at launch on thread launch_tid (Timeline
//     messages carry the offset to the kernel times' clock).
// A record is linked to a span iff span_id is non-zero. Strings and paths are
// interned per message.
constexpr size_t kKernelsFixedSize = 20;
constexpr size_t kKernelRecordSize = 72;
constexpr uint32_t kNoPath = 0xFFFFFFFFu;

// NvtxTimes payload (version 2):
//   u32 string_count | u32 path_count | u32 record_count
//   strings and paths as in Kernels
//   record_count x record: u32 path_index | u64 ranges | u64 self_ns
// ranges: NVTX ranges of that path popped since the last message; self_ns:
// their total time minus time in ranges nested inside them (on the same
// thread). Ranges still open are counted when they end.
constexpr size_t kNvtxTimesFixedSize = 12;
constexpr size_t kNvtxRecordSize = 20;

// SpanParents payload (version 2):
//   u32 count | count x (u8 trace_id[16] | u8 span_id[8] | u8 parent_span_id[8])
// Sent for spans the bridges reported with warpspan_span_parent, so the agent
// can count a span's kernels in its parent spans too.
constexpr size_t kSpanParentsFixedSize = 4;
constexpr size_t kSpanParentSize = 32;

// SpanNvtxTimes payload (version 2): as NvtxTimes, but each record is for
// the ranges that ended while a span was current on their thread:
//   record_count x record: u8 trace_id[16] | u8 span_id[8] | u32 path_index | u64 ranges | u64 total_ns
// total_ns is the stages' whole duration (nested ranges included), minus the
// stages of other spans nested inside them.
constexpr size_t kSpanNvtxRecordSize = 44;

// Timeline payload (version 3):
//   u64 mono_ns | u64 gpu_clock_ns   clock sample taken back to back: kernel
//                                    times - gpu_clock_ns + mono_ns = monotonic
//   u64 dropped_total                timeline events lost (ring full, agent busy)
//   u32 string_count | u32 path_count | u32 event_count
//   strings and paths as in Kernels
//   event_count x event: u32 tid | u32 kind | u32 path_index | u64 start_ns | u64 end_ns
//                        | u8 trace_id[16] | u8 span_id[8]
// kind 1: an NVTX range [start_ns, end_ns] (CLOCK_MONOTONIC) on thread tid,
//         with the span current when it was pushed (zero if none).
// kind 2: the span current on thread tid changed at start_ns to trace_id /
//         span_id (zero: no span); path_index is kNoPath.
constexpr size_t kTimelineFixedSize = 36;
constexpr size_t kTimelineEventSize = 52;
// kind 3: the library stopped recording at start_ns; requests still open
//         then are over as far as the timeline knows.
// kind 4: the library started recording again at start_ns.
constexpr uint32_t kEventRange = 1, kEventSpan = 2, kEventIdle = 3, kEventRecord = 4;

constexpr size_t kMaxStringLen = 2048;  // longer kernel names are truncated
constexpr size_t kMaxLabelLen = 256;    // longer NVTX messages are truncated
constexpr int kMaxNvtxDepth = 32;       // deeper NVTX ranges are not recorded

}  // namespace warpspan::wire
