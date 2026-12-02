// Warpspan capture library.
//
// Loaded into any CUDA process when CUDA_INJECTION64_PATH points at this .so.
// During CUDA initialisation the driver dlopen()s the library, looks up
// InitializeInjection by name (dlsym) and calls it.
//
// Flow:
//   1. A span bridge calls warpspan_set_span() whenever the active OTel span on
//      a thread changes; it is stored in a thread_local.
//   2. CUPTI Callback API: on every kernel launch (app thread) we store
//      correlation_id -> current span in a lock-free table.
//   3. CUPTI Activity API: completed kernel records (CUPTI worker thread or our
//      flush thread) are joined with that table on correlation_id.
//   4. Joined records are batched and sent to the agent over a unix
//      SOCK_SEQPACKET socket, non-blocking; dropped if the agent is busy.
//
// NVTX labels: when NVTX_INJECTION64_PATH also points at this .so, NVTX calls
// InitializeInjectionNvtx2 and routes nvtxRangePush/Pop (and the domain
// versions) here. Each thread keeps its stack of open ranges as one interned
// "label path" id; a launch records that id next to the span, and the agent
// turns the path into flame graph frames above the kernel. Interning a label
// takes a lock and may allocate, on the app thread that pushes the range; the
// launch path still only stores one more word. Each range is also timed (a
// clock read at push and pop) and its self time added to its path's counters,
// which the background thread sends every second: time per NVTX stage, like
// Nsight's NVTX rows, for CPU-only stages too.
//
// This code runs inside other people's processes: no exceptions, no allocation
// or locks on the launch path, no getenv() after initialisation (it races with
// the app's setenv()), logging only to stderr. One exception: the library is
// dlopen()ed, so glibc allocates its thread_local block lazily, on a thread's
// first launch, span change or NVTX range. -ftls-model=initial-exec would avoid
// that, but dlopen() then fails when the static TLS reserve is used up.

#include "include/warpspan.h"
#include "protocol.h"

#include <cupti.h>
// Tool side of NVTX: declarations and callback ids only, no NVTX client code.
#define NVTX_NO_IMPL
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cwchar>
#include <deque>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <pthread.h>
#include <signal.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#define WARPSPAN_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

namespace wire = warpspan::wire;

constexpr const char *kDefaultSocket = "/var/run/warpspan/warpspan.sock";
constexpr size_t kActivityBufferSize = 2u << 20;  // 2 MiB per CUPTI buffer
constexpr uint32_t kLaunchSlots = 1u << 17;       // must be a power of two
constexpr uint64_t kReconnectIntervalMs = 2000;
constexpr int kFlushIntervalMs = 1000;
constexpr int kControlIntervalMs = 100;  // divides kFlushIntervalMs

// ---------------------------------------------------------------------------
// Logging (stderr only; stdout belongs to the app)

bool g_quiet = false;

__attribute__((format(printf, 1, 2))) void log(const char *fmt, ...) {
  if (g_quiet) return;
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  if (n >= 0) std::fprintf(stderr, "warpspan: %s\n", buf);
}

bool env_true(const char *name) {
  const char *v = std::getenv(name);
  return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0;
}

uint64_t monotonic_ms() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000u + static_cast<uint64_t>(ts.tv_nsec) / 1000000u;
}

// ---------------------------------------------------------------------------
// Current span per thread (set by the span bridge)

struct SpanCtx {
  uint64_t w[3];  // raw bytes: trace_id[16] then span_id[8]
  bool valid() const { return (w[0] | w[1]) != 0 && w[2] != 0; }
};

thread_local SpanCtx t_span{};

// ---------------------------------------------------------------------------
// NVTX label paths.
//
// A label path is a node in a tree: (parent path, label). Node 0 is the root
// (no open range). Nodes are interned process-wide and never freed, so a path
// id stays valid for kernels still in flight. Labels that differ per call
// ("decode s3 f120") would make a new node each time. So once a parent has
// max_children children, a new label under it has its last run of digits
// replaced by '#' ("decode s3 f#") if at least kMinSimilar siblings already
// look the same that way; past 4 x max_children, every run of digits. Labels
// that merely contain a number ("conv2d" next to "conv3d") stay apart. Past
// max_paths new ranges share an overflow node and are counted.

constexpr uint32_t kRootPath = 0;
constexpr uint32_t kDefaultMaxPaths = 16384;
constexpr uint32_t kDefaultMaxChildren = 64;
constexpr uint32_t kMinSimilar = 8;
constexpr size_t kMaxRegistered = 4096;  // distinct registered strings and domains
constexpr size_t kKeyPrefix = sizeof(uint32_t);
constexpr const char *kOverflowLabel = "(more NVTX labels)";

// The node's key is the 4 parent bytes followed by the label; the map's
// string_views point into it. Never modified after insertion, and the deque
// never moves nodes, so views and label pointers stay valid.
struct LabelNode {
  uint32_t parent;
  bool overflow;  // stands for the labels that didn't fit under parent
  std::string key;
  uint32_t children = 0;
  const char *label() const { return key.data() + kKeyPrefix; }
  size_t label_len() const { return key.size() - kKeyPrefix; }
};

// Registered strings and domains are handles we hand out, interned by text.
struct NvtxString {
  std::string text;
};

struct Labels {
  std::mutex mu;
  std::deque<LabelNode> nodes;  // index = path id
  std::unordered_map<std::string_view, uint32_t> index;
  // Masked key (parent + label with '#' for digits) -> children of that
  // parent that mask to it; decides when a new label gets masked.
  std::unordered_map<std::string, uint32_t> similar;
  uint32_t max_paths = kDefaultMaxPaths + 1;  // + the root
  uint32_t max_children = kDefaultMaxChildren;
  std::atomic<uint64_t> dropped{0};           // ranges recorded as kOverflowLabel

  // Per path id: ranges popped and their self time (ns) since the last send.
  // Sized for every node the table can hold (max_paths plus one overflow node
  // per parent); null if the allocation failed, then ranges aren't timed.
  uint32_t capacity = 0;
  std::atomic<uint64_t> *ranges = nullptr;
  std::atomic<uint64_t> *time_ns = nullptr;

  std::mutex reg_mu;  // registered strings and domains
  std::unordered_map<std::string, NvtxString *> registered;
  NvtxString too_many{"(too many registered NVTX strings)"};
};

// Set once by the first InitializeInjectionNvtx2 and never freed. Atomic: the
// activity thread may already be reading it when NVTX initialises.
std::atomic<Labels *> g_labels_ptr{nullptr};
inline Labels *labels() { return g_labels_ptr.load(std::memory_order_acquire); }

// Replaces digit runs in text with '#': only the last run, or all of them.
// Returns the new length (never longer: a run becomes one character).
size_t mask_digits(const char *text, size_t len, bool all, char *out) {
  size_t last = len;  // start of the last digit run
  for (size_t i = len; i > 0; i--) {
    if (text[i - 1] >= '0' && text[i - 1] <= '9') {
      last = i - 1;
      while (last > 0 && text[last - 1] >= '0' && text[last - 1] <= '9') last--;
      break;
    }
  }
  size_t o = 0;
  for (size_t i = 0; i < len;) {
    const bool digit = text[i] >= '0' && text[i] <= '9';
    if (digit && (all || i == last)) {
      out[o++] = '#';
      while (i < len && text[i] >= '0' && text[i] <= '9') i++;
    } else {
      out[o++] = text[i++];
    }
  }
  return o;
}

uint32_t add_node_locked(Labels *L, uint32_t parent, bool overflow, std::string key) {
  const uint32_t id = static_cast<uint32_t>(L->nodes.size());
  L->nodes.push_back(LabelNode{parent, overflow, std::move(key)});
  const LabelNode &n = L->nodes.back();
  L->index.emplace(std::string_view(n.key), id);
  if (id == kRootPath || overflow) return id;
  L->nodes[parent].children++;
  char m[kKeyPrefix + wire::kMaxLabelLen];
  std::memcpy(m, n.key.data(), kKeyPrefix);
  std::string last;
  for (bool all : {false, true}) {
    const size_t len = mask_digits(n.label(), n.label_len(), all, m + kKeyPrefix);
    std::string masked(m, kKeyPrefix + len);
    if (masked == n.key || masked == last) continue;  // no digits, or only one run
    L->similar[masked]++;
    last = std::move(masked);
  }
  return id;
}


// Interns (parent, label). No thread_local buffers: this also runs from static
// and TLS destructors at exit, after the thread's TLS objects are gone. Past
// max_paths, new labels under a parent share one "(more NVTX labels)" node, so
// the table holds at most about twice max_paths nodes.
uint32_t intern_label(uint32_t parent, const char *text, size_t len) {
  Labels *L = labels();
  char buf[kKeyPrefix + wire::kMaxLabelLen];
  len = std::min(len, wire::kMaxLabelLen);
  std::memcpy(buf, &parent, kKeyPrefix);
  std::memcpy(buf + kKeyPrefix, text, len);
  const std::string_view key(buf, kKeyPrefix + len);
  bool first_overflow = false;
  uint32_t id;
  {
    std::lock_guard<std::mutex> lock(L->mu);
    auto it = L->index.find(key);
    if (it != L->index.end()) return it->second;
    std::string_view use = key;
    char mbuf[kKeyPrefix + wire::kMaxLabelLen];
    if (const LabelNode &p = L->nodes[parent]; !p.overflow && p.children >= L->max_children) {
      // Many labels under one parent: if this one looks like many of its
      // siblings but for a number, the number is likely a per-call id.
      std::memcpy(mbuf, &parent, kKeyPrefix);
      for (bool all : {false, true}) {
        if (all && p.children < 4 * L->max_children) break;
        const std::string_view masked(mbuf, kKeyPrefix + mask_digits(text, len, all, mbuf + kKeyPrefix));
        if (masked == key) break;  // no digits
        it = L->index.find(masked);
        if (it != L->index.end()) return it->second;
        auto sim = L->similar.find(std::string(masked));
        if (sim != L->similar.end() && sim->second >= kMinSimilar) {
          use = masked;
          break;
        }
      }
    }
    if (L->nodes.size() < L->max_paths) return add_node_locked(L, parent, false, std::string(use));
    first_overflow = L->dropped.fetch_add(1, std::memory_order_relaxed) == 0;
    if (L->nodes[parent].overflow) {
      id = parent;  // already inside an overflow node: don't nest them
    } else {
      // Steady state for per-call labels once full: look up without allocating.
      // (An app label spelled exactly like kOverflowLabel would be found here
      // too; harmless, it only changes where the overflow kernels show up.)
      char obuf[kKeyPrefix + 32];
      const size_t olen = std::strlen(kOverflowLabel);
      std::memcpy(obuf, &parent, kKeyPrefix);
      std::memcpy(obuf + kKeyPrefix, kOverflowLabel, olen);
      const std::string_view okey(obuf, kKeyPrefix + olen);
      auto oit = L->index.find(okey);
      id = oit != L->index.end() ? oit->second : add_node_locked(L, parent, true, std::string(okey));
    }
  }
  if (first_overflow)
    log("more than %u distinct NVTX label paths; new ones are recorded as \"%s\" "
        "(raise WARPSPAN_NVTX_MAX_LABELS)",
        L->max_paths - 1, kOverflowLabel);
  return id;
}

// Returns the handle for text (same text, same handle), at most kMaxRegistered.
NvtxString *register_string(std::string text) {
  Labels *L = labels();
  if (!L) return nullptr;
  std::lock_guard<std::mutex> lock(L->reg_mu);
  auto it = L->registered.find(text);
  if (it != L->registered.end()) return it->second;
  // Past the cap every new string or domain shares one handle. Domains only
  // need identity for pops, and all domains share the thread's stack anyway.
  if (L->registered.size() >= kMaxRegistered) return &L->too_many;
  auto *s = new (std::nothrow) NvtxString{text};
  if (!s) return &L->too_many;
  L->registered.emplace(std::move(text), s);
  return s;
}

std::string narrow(const wchar_t *w) {
  std::string out;
  for (; w && *w && out.size() < wire::kMaxLabelLen; w++) out.push_back((*w > 0 && *w < 0x80) ? static_cast<char>(*w) : '?');
  return out;
}

// One open range on a thread. domain is the NVTX domain handle (null for the
// default domain); ranges of different domains share the stack.
struct NvtxFrame {
  const void *domain;
  uint32_t path;
  uint64_t start_ns;  // clock at push
  uint64_t child_ns;  // time spent in ranges pushed inside this one (popped)
  uint64_t span_id;   // span current at push (its span_id bytes), 0 if none
  uint64_t trace[2];  // and its trace_id
  // Stage time of other (child) spans' stages nested inside this one: left
  // out of this span's stage, or the parent span counts it twice once the
  // child's rows are added to it.
  uint64_t other_stage_ns;
  uint32_t epoch;  // the recording epoch child_ns and other_stage_ns were counted in
};

// Off when WARPSPAN_DISABLE is set, CUPTI couldn't start, or in a forked
// child: then the per-span stores aren't filled at all.
std::atomic<bool> g_collect_off{false};

// The recording switch. Idle, the library stays loaded but its kernel launch
// hooks and CUPTI's kernel records are off, and NVTX ranges only keep their
// stack. The agent switches it with Control messages; WARPSPAN_RECORD=triggered
// starts idle (and goes back to idle whenever no agent is connected).
std::atomic<bool> g_recording{true};
std::atomic<uint64_t> g_record_since_ns{0};  // CLOCK_MONOTONIC when recording last started
std::atomic<uint32_t> g_record_epoch{1};     // changes at every start
bool g_start_idle = false;                   // set once at init

inline bool recording() { return g_recording.load(std::memory_order_relaxed); }

uint64_t monotonic_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000u + static_cast<uint64_t>(ts.tv_nsec);
}

// ---------------------------------------------------------------------------
// Timeline events: every NVTX range and span switch, with times, for the
// timeline view (ADR 0004). Each thread appends to its own ring (single
// producer, no lock); the timeline thread drains all rings every 25 ms. A full
// ring drops new events and counts them.

uint32_t thread_tid() {
  thread_local uint32_t tid = 0;
  if (tid == 0) tid = static_cast<uint32_t>(syscall(SYS_gettid));
  return tid;
}

struct TimelineEvent {
  uint32_t kind, path;
  uint64_t start, end;
  uint64_t trace[2], span;
};

constexpr uint32_t kRingSize = 2048;  // power of two; ~100 KB per thread
struct ThreadRing {
  std::atomic<uint64_t> head{0};  // written by the owner thread
  std::atomic<uint64_t> tail{0};  // written by the timeline thread
  std::atomic<uint64_t> dropped{0};
  std::atomic<bool> dead{false};  // the owner thread exited
  uint32_t tid = 0;
  uint32_t epoch = 0;  // owner thread only: the recording epoch of its last event
  TimelineEvent ev[kRingSize];
};

std::atomic<bool> g_timeline_on{false};  // set once CUPTI runs, unless WARPSPAN_TIMELINE=0
std::mutex g_rings_mu;                    // guards g_rings (taken once per thread, and by the drainer)
std::vector<ThreadRing *> *g_rings = nullptr;
pthread_key_t g_ring_key;
thread_local ThreadRing *t_ring = nullptr;

ThreadRing *new_ring() {
  auto *r = new (std::nothrow) ThreadRing;  // events left uninitialised: no 100 KB memset
  if (!r) return nullptr;
  r->tid = thread_tid();
  {
    std::lock_guard<std::mutex> lock(g_rings_mu);
    if (g_rings) g_rings->push_back(r);
  }
  t_ring = r;
  pthread_setspecific(g_ring_key, r);  // its destructor marks the ring dead at thread exit
  return r;
}

inline void ring_push(ThreadRing *r, uint32_t kind, uint32_t path, uint64_t start, uint64_t end,
                      const uint64_t *span_w) {
  const uint64_t h = r->head.load(std::memory_order_relaxed);
  if (h - r->tail.load(std::memory_order_acquire) >= kRingSize) {
    r->dropped.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  TimelineEvent &e = r->ev[h & (kRingSize - 1)];
  e.kind = kind;
  e.path = path;
  e.start = start;
  e.end = end;
  e.trace[0] = span_w ? span_w[0] : 0;
  e.trace[1] = span_w ? span_w[1] : 0;
  e.span = span_w ? span_w[2] : 0;
  r->head.store(h + 1, std::memory_order_release);
}

// The calling thread's ring while recording, or null. A thread's first event
// since recording (re)started is preceded by the span it is in, which was
// set while nothing was recorded.
inline ThreadRing *timeline_ring(bool span_event = false) {
  if (!g_timeline_on.load(std::memory_order_relaxed) || !recording()) return nullptr;
  ThreadRing *r = t_ring;
  if (!r && !(r = new_ring())) return nullptr;
  const uint32_t epoch = g_record_epoch.load(std::memory_order_relaxed);
  if (r->epoch != epoch) {
    r->epoch = epoch;
    if (!span_event && t_span.valid())
      ring_push(r, wire::kEventSpan, kRootPath, g_record_since_ns.load(std::memory_order_relaxed), 0, t_span.w);
  }
  return r;
}

inline void timeline_push(uint32_t kind, uint32_t path, uint64_t start, uint64_t end, const uint64_t *span_w) {
  if (ThreadRing *r = timeline_ring(kind == wire::kEventSpan)) ring_push(r, kind, path, start, end, span_w);
}

// A span's stages (its outermost NVTX ranges) are also counted per (span,
// path): in a small per-thread table (no lock), moved to a shared store when
// it fills, is a second old, or the thread's span changes, and sent by the
// background thread. Entries of a thread that exits before that are lost.
struct SpanRange {
  uint64_t w[3];  // the span: trace_id[16], span_id[8]
  uint32_t path;
  uint64_t ranges, ns;
};
constexpr int kThreadSpanRanges = 16;
constexpr size_t kMaxPendingSpanRanges = 1u << 17;
constexpr size_t kMaxPendingBeforeInit = 4096;  // before CUDA starts there is no sender
constexpr uint64_t kThreadTableMaxAgeNs = 1000000000;

struct ThreadSpanRanges {  // trivially destructible: safe in exit-time pops
  SpanRange r[kThreadSpanRanges];
  int n;
  uint64_t first_ns;  // when the oldest entry was added
};
thread_local ThreadSpanRanges t_span_ranges;

struct SpanRangeStore {
  std::mutex mu;
  std::vector<SpanRange> pending;
  std::atomic<uint64_t> dropped{0};
};

std::atomic<SpanRangeStore *> g_span_ranges{nullptr};  // for readers that mustn't create it

// Never freed. The lock is held only to append or swap a vector; it is held
// across fork() so a child never inherits it locked. Created at
// initialisation (under the init locks) or by the first span stage.
SpanRangeStore *span_range_store() {
  static SpanRangeStore *s = [] {
    auto *st = new (std::nothrow) SpanRangeStore();
    if (st) {
      pthread_atfork([] { span_range_store()->mu.lock(); }, [] { span_range_store()->mu.unlock(); },
                     [] {
                       g_collect_off.store(true);  // a child can't send
                       span_range_store()->mu.unlock();
                     });
      g_span_ranges.store(st, std::memory_order_release);
    }
    return st;
  }();
  return s;
}

bool collecting();
bool g_ready_for_stores();

// Moves this thread's table to the store.
void flush_thread_span_ranges() {
  ThreadSpanRanges &t = t_span_ranges;
  if (t.n == 0) return;
  if (SpanRangeStore *st = collecting() ? span_range_store() : nullptr) {
    std::lock_guard<std::mutex> lock(st->mu);
    const size_t cap = g_ready_for_stores() ? kMaxPendingSpanRanges : kMaxPendingBeforeInit;
    if (st->pending.size() + t.n <= cap)
      st->pending.insert(st->pending.end(), t.r, t.r + t.n);
    else
      st->dropped.fetch_add(t.n, std::memory_order_relaxed);
  }
  t.n = 0;
}

void record_span_range(const SpanCtx &span, uint32_t path, uint64_t ns, uint64_t now) {
  ThreadSpanRanges &t = t_span_ranges;
  bool found = false;
  for (int i = 0; i < t.n && !found; i++) {
    SpanRange &r = t.r[i];
    if (r.path == path && r.w[2] == span.w[2] && r.w[0] == span.w[0] && r.w[1] == span.w[1]) {
      r.ranges++;
      r.ns += ns;
      found = true;
    }
  }
  if (!found) {
    if (t.n == kThreadSpanRanges) flush_thread_span_ranges();
    if (t.n == 0) t.first_ns = now;
    t.r[t.n++] = SpanRange{{span.w[0], span.w[1], span.w[2]}, path, 1, ns};
  }
  // A span that stays current (a training loop) still gets its stages sent.
  if (now - t.first_ns > kThreadTableMaxAgeNs) flush_thread_span_ranges();
}

// Adds one popped range to its path's counters: two relaxed atomic adds.
void record_range(uint32_t path, uint64_t self_ns) {
  Labels *L = labels();
  if (path == kRootPath || !L->ranges || path >= L->capacity) return;
  L->ranges[path].fetch_add(1, std::memory_order_relaxed);
  L->time_ns[path].fetch_add(self_ns, std::memory_order_relaxed);
}

struct NvtxStack {
  NvtxFrame f[wire::kMaxNvtxDepth];
  int depth = 0;
  int overflow = 0;  // ranges pushed past kMaxNvtxDepth, not recorded
};

thread_local NvtxStack t_nvtx;
thread_local uint32_t t_path = kRootPath;  // read at every launch

// Copies an NVTX message into buf (ASCII; other characters become '?').
size_t nvtx_message(const nvtxEventAttributes_t *attr, char *buf) {
  if (!attr) return 0;
  const size_t max = wire::kMaxLabelLen;
  switch (attr->messageType) {
    case NVTX_MESSAGE_TYPE_ASCII:
      if (attr->message.ascii) {
        size_t n = strnlen(attr->message.ascii, max);
        std::memcpy(buf, attr->message.ascii, n);
        return n;
      }
      return 0;
    case NVTX_MESSAGE_TYPE_UNICODE: {
      size_t n = 0;
      for (const wchar_t *w = attr->message.unicode; w && *w && n < max; w++)
        buf[n++] = (*w > 0 && *w < 0x80) ? static_cast<char>(*w) : '?';
      return n;
    }
    case NVTX_MESSAGE_TYPE_REGISTERED:
      if (attr->message.registered) {
        const auto *s = reinterpret_cast<const NvtxString *>(attr->message.registered);
        size_t n = std::min(s->text.size(), max);
        std::memcpy(buf, s->text.data(), n);
        return n;
      }
      return 0;
    default:
      return 0;
  }
}

int nvtx_push(const void *domain, const char *text, size_t len) {
  NvtxStack &s = t_nvtx;
  if (s.depth >= wire::kMaxNvtxDepth) return s.depth + s.overflow++;
  const uint32_t parent = s.depth ? s.f[s.depth - 1].path : kRootPath;
  if (len == 0) text = "(unnamed range)", len = std::strlen(text);
  const uint32_t id = intern_label(parent, text, len);
  const bool sv = t_span.valid();
  s.f[s.depth++] = NvtxFrame{domain, id, monotonic_ns(), 0, sv ? t_span.w[2] : 0, {sv ? t_span.w[0] : 0, sv ? t_span.w[1] : 0}, 0, 0};
  t_path = id;
  return s.depth - 1;
}

int nvtx_push_attr(const void *domain, const nvtxEventAttributes_t *attr) {
  char buf[wire::kMaxLabelLen];
  return nvtx_push(domain, buf, nvtx_message(attr, buf));
}

int nvtx_pop(const void *domain) {
  NvtxStack &s = t_nvtx;
  if (s.overflow > 0) return s.depth + --s.overflow;
  int i = s.depth - 1;
  while (i >= 0 && s.f[i].domain != domain) i--;  // usually the top
  if (i < 0) return -1;
  // Self time: the range's duration minus that of ranges nested inside it.
  // Idle: only the stack is kept. A range open when recording started counts
  // from that moment.
  const bool rec = recording();
  // Time counted inside a frame during an earlier recording doesn't belong
  // to this one.
  const uint32_t epoch = g_record_epoch.load(std::memory_order_relaxed);
  auto fresh = [epoch](NvtxFrame &f) -> NvtxFrame & {
    if (f.epoch != epoch) f.child_ns = f.other_stage_ns = 0, f.epoch = epoch;
    return f;
  };
  fresh(s.f[i]);
  const uint64_t now = monotonic_ns();
  const uint64_t began = std::max(s.f[i].start_ns, g_record_since_ns.load(std::memory_order_relaxed));
  const uint64_t dur = rec && now > began ? now - began : 0;
  // Popped out of order: the range above it stays open and moves to the
  // parent, which gets its whole duration when it ends. Leave that part out
  // here, so it's counted once.
  uint64_t over = 0;
  if (i + 1 < s.depth) over = std::min(dur, now > s.f[i + 1].start_ns ? now - s.f[i + 1].start_ns : 0);
  const uint64_t inside = s.f[i].child_ns + over;
  const uint64_t self = dur > inside ? dur - inside : 0;
  if (rec) {
    record_range(s.f[i].path, self);
    const uint64_t w[3] = {s.f[i].trace[0], s.f[i].trace[1], s.f[i].span_id};
    timeline_push(wire::kEventRange, s.f[i].path, began, now, w);
  }
  // Per span, only the span's stages: ranges pushed and popped while it was
  // current, directly inside it (not inside another of its ranges), with
  // their whole duration. Nested detail is in the per-path totals above.
  if (t_span.valid() && s.f[i].span_id == t_span.w[2] && s.f[i].path != kRootPath &&
      (i == 0 || s.f[i - 1].span_id != s.f[i].span_id) && collecting()) {
    const uint64_t whole = dur - over;
    record_span_range(t_span, s.f[i].path, whole > s.f[i].other_stage_ns ? whole - s.f[i].other_stage_ns : 0, now);
    // Inside another span's stage: tell that stage to leave this time out.
    if (i > 0 && s.f[i - 1].span_id != 0) {
      int j = i - 1;
      while (j > 0 && s.f[j - 1].span_id == s.f[i - 1].span_id) j--;
      fresh(s.f[j]).other_stage_ns += whole;
    }
  }
  if (i > 0) fresh(s.f[i - 1]).child_ns += dur - over;
  // Ranges of other domains above the popped one get re-parented.
  for (int j = i; j + 1 < s.depth; j++) {
    const uint32_t old_parent = s.f[j].path, old_id = s.f[j + 1].path;
    const uint32_t parent = j ? s.f[j - 1].path : kRootPath;
    uint32_t id = parent;
    if (old_id != old_parent) {  // equal: the range wasn't recorded (table full)
      char label[wire::kMaxLabelLen];
      size_t len;
      {
        Labels *L = labels();
        std::lock_guard<std::mutex> lock(L->mu);
        const LabelNode &n = L->nodes[old_id];
        len = std::min(n.label_len(), sizeof label);
        std::memcpy(label, n.label(), len);
      }
      id = intern_label(parent, label, len);
    }
    s.f[j] = s.f[j + 1];  // keeps its start and child time
    s.f[j].path = id;
  }
  s.depth--;
  t_path = s.depth ? s.f[s.depth - 1].path : kRootPath;
  return s.depth;
}

// NVTX entry points (signatures from nvToolsExt.h).
int NVTX_API on_nvtx_range_push_ex(const nvtxEventAttributes_t *attr) { return nvtx_push_attr(nullptr, attr); }
int NVTX_API on_nvtx_range_push_a(const char *message) {
  return nvtx_push(nullptr, message ? message : "", message ? strnlen(message, wire::kMaxLabelLen) : 0);
}
int NVTX_API on_nvtx_range_push_w(const wchar_t *message) {
  nvtxEventAttributes_t attr{};
  attr.messageType = NVTX_MESSAGE_TYPE_UNICODE;
  attr.message.unicode = message;
  return nvtx_push_attr(nullptr, &attr);
}
int NVTX_API on_nvtx_range_pop() { return nvtx_pop(nullptr); }
int NVTX_API on_nvtx_domain_range_push_ex(nvtxDomainHandle_t domain, const nvtxEventAttributes_t *attr) {
  return nvtx_push_attr(domain, attr);
}
int NVTX_API on_nvtx_domain_range_pop(nvtxDomainHandle_t domain) { return nvtx_pop(domain); }

// Domains only need distinct handles; registered strings carry their text.
// Both are interned by text, so apps that register per call don't leak.
nvtxDomainHandle_t NVTX_API on_nvtx_domain_create_a(const char *name) {
  return reinterpret_cast<nvtxDomainHandle_t>(
      register_string(std::string("\x01domain:") + (name ? std::string(name, strnlen(name, wire::kMaxLabelLen)) : "")));
}
nvtxDomainHandle_t NVTX_API on_nvtx_domain_create_w(const wchar_t *name) {
  return reinterpret_cast<nvtxDomainHandle_t>(register_string("\x01domain:" + narrow(name)));
}
nvtxStringHandle_t NVTX_API on_nvtx_register_string_a(nvtxDomainHandle_t, const char *text) {
  return reinterpret_cast<nvtxStringHandle_t>(
      register_string(text ? std::string(text, strnlen(text, wire::kMaxLabelLen)) : std::string()));
}
nvtxStringHandle_t NVTX_API on_nvtx_register_string_w(nvtxDomainHandle_t, const wchar_t *text) {
  return reinterpret_cast<nvtxStringHandle_t>(register_string(narrow(text)));
}

// ---------------------------------------------------------------------------
// Launch table: correlation_id -> span and NVTX path. Direct-mapped ring
// written by app threads at launch and read by the activity thread. Each slot
// is a seqlock: the writer clears corr, writes the span, then publishes corr;
// the reader accepts the span only if corr is the same before and after.

struct alignas(64) LaunchSlot {  // one cache line per slot
  std::atomic<uint32_t> corr;
  std::atomic<uint32_t> path;
  std::atomic<uint64_t> w[3];
  std::atomic<uint64_t> launch_ns;  // CLOCK_MONOTONIC at launch, for the timeline
  std::atomic<uint32_t> tid;        // launching thread
};

struct LaunchInfo {
  SpanCtx span;
  uint32_t path, tid;
  uint64_t launch_ns;
};

LaunchSlot *g_launches = nullptr;

inline void record_launch(uint32_t corr) {
  LaunchSlot &slot = g_launches[corr & (kLaunchSlots - 1)];
  // A runtime launch can also fire the driver callback with the same id.
  if (slot.corr.load(std::memory_order_relaxed) == corr) return;
  const SpanCtx s = t_span;
  const uint32_t path = t_path;
  const bool tl = g_timeline_on.load(std::memory_order_relaxed);
  // A thread already in a span when recording started has to say so first.
  // Only with a ring it already has (a span change makes one): no allocation here.
  if (tl && t_ring) timeline_ring();
  const uint64_t now = tl ? monotonic_ns() : 0;  // vDSO clock read, ~20 ns
  const uint32_t tid = tl ? thread_tid() : 0;
  slot.corr.store(0, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  for (int i = 0; i < 3; i++) slot.w[i].store(s.w[i], std::memory_order_relaxed);
  slot.path.store(path, std::memory_order_relaxed);
  slot.launch_ns.store(now, std::memory_order_relaxed);
  slot.tid.store(tid, std::memory_order_relaxed);
  slot.corr.store(corr, std::memory_order_release);
}

bool lookup_launch(uint32_t corr, LaunchInfo *li) {
  LaunchSlot &slot = g_launches[corr & (kLaunchSlots - 1)];
  if (slot.corr.load(std::memory_order_acquire) != corr) return false;
  for (int i = 0; i < 3; i++) li->span.w[i] = slot.w[i].load(std::memory_order_relaxed);
  li->path = slot.path.load(std::memory_order_relaxed);
  li->launch_ns = slot.launch_ns.load(std::memory_order_relaxed);
  li->tid = slot.tid.load(std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_acquire);
  return slot.corr.load(std::memory_order_relaxed) == corr;
}

// ---------------------------------------------------------------------------
// Little-endian byte writer

struct Bytes {
  std::vector<uint8_t> buf;
  void u16(uint16_t v) { raw(&v, sizeof v); }
  void u32(uint32_t v) { raw(&v, sizeof v); }
  void u64(uint64_t v) { raw(&v, sizeof v); }
  void raw(const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    buf.insert(buf.end(), b, b + n);
  }
  void str16(const char *s, size_t n) {
    u16(static_cast<uint16_t>(n));
    raw(s, n);
  }
};

void put_header(Bytes &out, wire::MessageType type, size_t payload_len) {
  out.u32(wire::kMagic);
  out.u16(wire::kVersion);
  out.u16(type);
  out.u32(static_cast<uint32_t>(payload_len));
  out.u32(static_cast<uint32_t>(getpid()));
}

// HELLO: process metadata the agent turns into OTel resource attributes.
// Built once at init, so no getenv() happens on our threads later.
Bytes build_hello() {
  std::vector<std::pair<std::string, std::string>> kv;
  char exe[4096];
  ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
  if (n > 0) {
    exe[n] = '\0';
    const char *slash = std::strrchr(exe, '/');
    kv.emplace_back("process.executable.name", slash ? slash + 1 : exe);
  }
  char host[256] = {};
  if (gethostname(host, sizeof host - 1) == 0) kv.emplace_back("host.name", host);
  for (const char *name : {"OTEL_SERVICE_NAME", "OTEL_RESOURCE_ATTRIBUTES"}) {
    const char *v = std::getenv(name);
    if (v && *v) kv.emplace_back(std::string("env.") + name, std::string(v).substr(0, 4096));
  }

  kv.emplace_back(wire::kHelloControlKey, "1");  // this library reads Control messages

  Bytes payload;
  payload.u32(static_cast<uint32_t>(kv.size()));
  for (auto &[k, v] : kv) {
    payload.str16(k.data(), k.size());
    payload.str16(v.data(), v.size());
  }
  Bytes msg;
  put_header(msg, wire::kHello, payload.buf.size());
  msg.raw(payload.buf.data(), payload.buf.size());
  return msg;
}

// ---------------------------------------------------------------------------
// Global state. Heap-allocated and never freed: CUPTI threads may still run
// while static destructors execute at exit.

struct State {
  std::string socket_path;  // empty: don't send
  FILE *debug = nullptr;
  Bytes hello;

  std::atomic<bool> disabled{false};

  std::atomic<uint64_t> kernels{0};
  std::atomic<uint64_t> kernels_linked{0};
  std::atomic<uint64_t> dropped{0};  // CUPTI overflow + agent busy
  std::atomic<uint64_t> unsent{0};   // no agent connected

  std::mutex flush_mu;  // serialises cuptiActivityFlushAll calls

  // Guarded by out_mu.
  std::mutex out_mu;
  int fd = -1;
  int control = -1;  // the agent's last Control on this connection: 1 record, 0 idle, -1 none yet
  // After a send wait times out, no send waits again until this time: a
  // slow-but-alive agent costs one kSendWaitMs per second at most, not one
  // per message (out_mu is held during the wait, and CUPTI needs it).
  uint64_t no_wait_until_ms = 0;
  uint64_t last_connect_attempt_ms = 0;
  bool logged_connect_failure = false;
  Bytes strings, paths, records;
  uint32_t string_count = 0, path_count = 0, record_count = 0;
  // CUPTI's name pointers and label c_str()s -> string index in this message.
  std::unordered_map<const char *, uint32_t> string_index;
  std::unordered_map<uint32_t, uint32_t> path_index;  // label path id -> path index in this message
};

State *g = nullptr;
// Set once InitializeInjection has finished. CUPTI callbacks can only run after
// start_cupti, but warpspan_flush can be called from any thread at any time.
std::atomic<bool> g_ready{false};

bool g_ready_for_stores() { return g_ready.load(std::memory_order_acquire); }

bool collecting() {
  if (g_collect_off.load(std::memory_order_relaxed) || !recording()) return false;
  return !(g_ready.load(std::memory_order_acquire) && g->disabled.load(std::memory_order_relaxed));
}

// --- socket (out_mu held) ---------------------------------------------------

void close_socket_locked() {
  if (g->fd >= 0) close(g->fd);
  g->fd = -1;
  g->control = -1;
}

// Reads the agent's Control messages (out_mu held) and returns whether to
// record now: what the agent last said on this connection, else how the
// library was started. With WARPSPAN_RECORD=triggered and no agent, idle.
bool read_control_locked() {
  while (g->fd >= 0) {
    uint8_t buf[64];
    const ssize_t n = recv(g->fd, buf, sizeof buf, MSG_DONTWAIT);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
    if (n <= 0) {  // the agent is gone
      log("lost connection to agent, will reconnect");
      close_socket_locked();
      break;
    }
    uint32_t magic, flags;
    uint16_t type;
    if (static_cast<size_t>(n) < wire::kHeaderSize + wire::kControlSize) continue;
    std::memcpy(&magic, buf, 4);
    std::memcpy(&type, buf + 6, 2);
    std::memcpy(&flags, buf + wire::kHeaderSize, 4);
    if (magic == wire::kMagic && type == wire::kControl) g->control = (flags & wire::kControlRecord) ? 1 : 0;
  }
  if (g->fd >= 0 && g->control >= 0) return g->control == 1;
  return !g_start_idle;
}

// Kernel batches arrive in bursts (a full 2 MiB CUPTI buffer becomes ~35
// messages at once) and the socket queues only ~200 KiB for an unprivileged
// agent. So a batch send waits up to kSendWaitMs in total for the agent to
// drain the queue instead of dropping at once. This runs on CUPTI's worker
// thread or the flush thread, and on an app thread only inside
// warpspan_flush() or the exit flush; never on the launch path. After one
// timeout, sends stop waiting until a send succeeds again, so a stalled agent
// costs kSendWaitMs once per stall, not once per message or buffer.
constexpr int kSendWaitMs = 50;
constexpr uint64_t kNoWaitAfterTimeoutMs = 1000;

bool send_locked(const Bytes &msg, bool wait = false) {
  if (g->fd < 0) return false;
  const uint64_t deadline = monotonic_ms() + kSendWaitMs;
  for (;;) {
    // SOCK_SEQPACKET sends the whole message or fails.
    if (send(g->fd, msg.buf.data(), msg.buf.size(), MSG_DONTWAIT | MSG_NOSIGNAL) >= 0) return true;
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      const uint64_t now = monotonic_ms();
      if (wait && now >= g->no_wait_until_ms && now < deadline) {
        pollfd p{g->fd, POLLOUT, 0};
        const int r = poll(&p, 1, static_cast<int>(deadline - now));
        if (r > 0 || (r < 0 && errno == EINTR)) continue;  // retry until the deadline
        g->no_wait_until_ms = monotonic_ms() + kNoWaitAfterTimeoutMs;
      }
      return false;  // agent busy: drop
    }
    log("lost connection to agent (%s), will reconnect", std::strerror(errno));
    close_socket_locked();
    return false;
  }
}

void connect_locked() {
  if (g->fd >= 0 || g->socket_path.empty()) return;
  uint64_t now = monotonic_ms();
  if (g->last_connect_attempt_ms != 0 && now - g->last_connect_attempt_ms < kReconnectIntervalMs) return;
  g->last_connect_attempt_ms = now;

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, g->socket_path.c_str(), g->socket_path.size() + 1);
  int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (fd < 0) return;
  if (connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) {
    if (!g->logged_connect_failure) {
      log("agent not reachable at %s (%s); retrying in the background", g->socket_path.c_str(),
          std::strerror(errno));
      g->logged_connect_failure = true;
    }
    close(fd);
    return;
  }
  g->fd = fd;
  g->control = -1;
  if (!send_locked(g->hello)) {
    close_socket_locked();  // the agent rejects kernels without a hello
    return;
  }
  log("connected to agent at %s", g->socket_path.c_str());
  g->logged_connect_failure = false;
}

// --- kernel batches (out_mu held) -------------------------------------------

void flush_batch_locked() {
  if (g->record_count > 0) {
    Bytes msg;
    const size_t payload_len =
        wire::kKernelsFixedSize + g->strings.buf.size() + g->paths.buf.size() + g->records.buf.size();
    msg.buf.reserve(wire::kHeaderSize + payload_len);
    put_header(msg, wire::kKernels, payload_len);
    msg.u64(g->dropped.load(std::memory_order_relaxed));
    msg.u32(g->string_count);
    msg.u32(g->path_count);
    msg.u32(g->record_count);
    msg.raw(g->strings.buf.data(), g->strings.buf.size());
    msg.raw(g->paths.buf.data(), g->paths.buf.size());
    msg.raw(g->records.buf.data(), g->records.buf.size());
    if (!send_locked(msg, /*wait=*/true)) g->dropped.fetch_add(g->record_count, std::memory_order_relaxed);
  }
  g->strings.buf.clear();
  g->paths.buf.clear();
  g->records.buf.clear();
  g->string_count = g->path_count = g->record_count = 0;
  g->string_index.clear();
  g->path_index.clear();
}

// The labels of a path, outermost first. Label strings live as long as the
// process, so the pointers stay valid after the lock is released.
struct LabelChain {
  const char *text[wire::kMaxNvtxDepth];
  size_t len[wire::kMaxNvtxDepth];
  int depth = 0;
};

void label_chain(uint32_t path, LabelChain *c) {
  c->depth = 0;
  Labels *L = labels();
  if (path == kRootPath || !L) return;
  std::lock_guard<std::mutex> lock(L->mu);
  const char *rev[wire::kMaxNvtxDepth];
  size_t rlen[wire::kMaxNvtxDepth];
  int n = 0;
  for (uint32_t id = path; id != kRootPath && id < L->nodes.size() && n < wire::kMaxNvtxDepth;) {
    const LabelNode &node = L->nodes[id];
    rev[n] = node.label();
    rlen[n] = node.label_len();
    n++;
    id = node.parent;
  }
  for (int i = 0; i < n; i++) {
    c->text[i] = rev[n - 1 - i];
    c->len[i] = rlen[n - 1 - i];
  }
  c->depth = n;
}

uint32_t add_string_locked(const char *s, size_t len) {
  auto it = g->string_index.find(s);
  if (it != g->string_index.end()) return it->second;
  const uint32_t i = g->string_count++;
  g->strings.str16(s, len);
  g->string_index.emplace(s, i);
  return i;
}

// Bytes a record adds to the current message, counting strings and the path
// only if this message doesn't have them yet.
size_t record_need_locked(const char *name, size_t name_len, uint32_t path, const LabelChain &chain) {
  size_t need = wire::kKernelRecordSize;
  if (!g->string_index.count(name)) need += 2 + name_len;
  if (chain.depth > 0 && !g->path_index.count(path)) {
    need += 2 + 4 * static_cast<size_t>(chain.depth);
    for (int i = 0; i < chain.depth; i++)
      if (!g->string_index.count(chain.text[i])) need += 2 + chain.len[i];
  }
  return need;
}

void add_kernel_locked(const char *name, uint64_t start, uint64_t end, uint32_t device, const SpanCtx &span,
                       uint32_t path, uint32_t context, uint32_t stream, uint32_t launch_tid, uint64_t launch_ns) {
  if (!name) name = "<unknown kernel>";
  const size_t name_len = strnlen(name, wire::kMaxStringLen);
  // Most kernels repeat a path already in this message: then the label store
  // (and its lock) isn't touched.
  bool known = path != kRootPath && g->path_index.count(path);
  LabelChain chain;
  if (path != kRootPath && !known) label_chain(path, &chain);
  const size_t used = wire::kHeaderSize + wire::kKernelsFixedSize + g->strings.buf.size() + g->paths.buf.size() +
                      g->records.buf.size();
  if (used + record_need_locked(name, name_len, path, chain) > wire::kMaxMessage) {
    flush_batch_locked();
    if (known) label_chain(path, &chain);
    known = false;
  }

  const uint32_t name_index = add_string_locked(name, name_len);
  uint32_t path_index = wire::kNoPath;
  if (known) {
    path_index = g->path_index.find(path)->second;
  } else if (chain.depth > 0) {
    uint32_t idx[wire::kMaxNvtxDepth];
    for (int i = 0; i < chain.depth; i++) idx[i] = add_string_locked(chain.text[i], chain.len[i]);
    g->paths.u16(static_cast<uint16_t>(chain.depth));
    for (int i = 0; i < chain.depth; i++) g->paths.u32(idx[i]);
    path_index = g->path_count++;
    g->path_index.emplace(path, path_index);
  }

  Bytes &r = g->records;
  r.u64(start);
  r.u64(end);
  r.raw(span.w, sizeof span.w);  // trace_id[16] + span_id[8], zero if unlinked
  r.u32(name_index);
  r.u32(device);
  r.u32(path_index);
  r.u32(context);
  r.u32(stream);
  r.u32(launch_tid);
  r.u64(launch_ns);
  g->record_count++;
}

// --- NVTX range times --------------------------------------------------------
//
// Every second the background thread takes the counters of each path that had
// ranges popped and sends them as NVTX_TIMES messages. Runs off the app's
// threads; the label lock is taken per path, never together with out_mu.

struct NvtxTimesMsg {
  Bytes strings, paths, records;
  uint32_t string_count = 0, path_count = 0, record_count = 0;
  std::unordered_map<const char *, uint32_t> string_index;
  struct Taken {
    uint32_t path;
    uint64_t ranges, ns;
  };
  std::vector<Taken> taken;  // put back if the message can't be sent

  size_t size() const {
    return wire::kHeaderSize + wire::kNvtxTimesFixedSize + strings.buf.size() + paths.buf.size() + records.buf.size();
  }
  uint32_t add_string(const char *s, size_t len) {
    auto it = string_index.find(s);
    if (it != string_index.end()) return it->second;
    strings.str16(s, len);
    string_index.emplace(s, string_count);
    return string_count++;
  }
};

void put_back(Labels *L, const NvtxTimesMsg &m) {
  for (const auto &t : m.taken) {
    L->ranges[t.path].fetch_add(t.ranges, std::memory_order_relaxed);
    L->time_ns[t.path].fetch_add(t.ns, std::memory_order_relaxed);
  }
}

// Returns false if the message couldn't be sent (its counts are put back).
bool send_nvtx_msg(Labels *L, NvtxTimesMsg &m) {
  if (m.record_count == 0) return true;
  Bytes msg;
  const size_t payload_len = m.size() - wire::kHeaderSize;
  msg.buf.reserve(m.size());
  put_header(msg, wire::kNvtxTimes, payload_len);
  msg.u32(m.string_count);
  msg.u32(m.path_count);
  msg.u32(m.record_count);
  msg.raw(m.strings.buf.data(), m.strings.buf.size());
  msg.raw(m.paths.buf.data(), m.paths.buf.size());
  msg.raw(m.records.buf.data(), m.records.buf.size());
  bool sent;
  {
    std::lock_guard<std::mutex> lock(g->out_mu);
    sent = send_locked(msg, /*wait=*/true);
  }
  if (!sent) put_back(L, m);  // no agent or busy: try again next second
  m = NvtxTimesMsg{};
  return sent;
}

void send_nvtx_times() {
  Labels *L = labels();
  if (!L || !L->ranges || !g) return;
  {
    std::lock_guard<std::mutex> lock(g->out_mu);
    if (g->fd < 0) return;  // keep counting until an agent is there
  }
  uint32_t n;
  {
    std::lock_guard<std::mutex> lock(L->mu);
    n = static_cast<uint32_t>(std::min<size_t>(L->nodes.size(), L->capacity));
  }
  NvtxTimesMsg m;
  LabelChain chain;
  for (uint32_t id = 1; id < n; id++) {
    // Both: a pop adds to the counters one after the other, so one can be
    // taken without the other.
    if (L->ranges[id].load(std::memory_order_relaxed) == 0 && L->time_ns[id].load(std::memory_order_relaxed) == 0)
      continue;
    label_chain(id, &chain);
    if (chain.depth == 0) continue;
    size_t need = wire::kNvtxRecordSize + 2 + 4 * static_cast<size_t>(chain.depth);
    for (int i = 0; i < chain.depth; i++)
      if (!m.string_index.count(chain.text[i])) need += 2 + chain.len[i];
    if (m.size() + need > wire::kMaxMessage && !send_nvtx_msg(L, m)) return;  // retry next second
    const uint64_t ranges = L->ranges[id].exchange(0, std::memory_order_relaxed);
    const uint64_t ns = L->time_ns[id].exchange(0, std::memory_order_relaxed);
    m.taken.push_back({id, ranges, ns});
    uint32_t idx[wire::kMaxNvtxDepth];
    for (int i = 0; i < chain.depth; i++) idx[i] = m.add_string(chain.text[i], chain.len[i]);
    m.paths.u16(static_cast<uint16_t>(chain.depth));
    for (int i = 0; i < chain.depth; i++) m.paths.u32(idx[i]);
    m.records.u32(m.path_count++);
    m.records.u64(ranges);
    m.records.u64(ns);
    m.record_count++;
  }
  send_nvtx_msg(L, m);
}

// --- span parents --------------------------------------------------------------
//
// Span -> parent edges from warpspan_span_parent, kept from the first call
// (spans often start before CUDA does) and sent by the background thread.
// Bounded; past it edges are dropped, and their kernels count in their own
// span only.

constexpr size_t kMaxPendingEdges = 1u << 16;
using Edge = std::array<uint64_t, 4>;  // trace_id[16], span_id[8], parent_span_id[8]

struct Edges {
  std::mutex mu;
  std::vector<Edge> pending;
  std::atomic<uint64_t> dropped{0};
};

std::atomic<Edges *> g_edges{nullptr};  // for readers that mustn't create it

// Never freed: bridges may call in during exit. Lock held across fork().
Edges *edges_store() {
  static Edges *e = [] {
    auto *st = new (std::nothrow) Edges();
    if (st) {
      pthread_atfork([] { edges_store()->mu.lock(); }, [] { edges_store()->mu.unlock(); },
                     [] {
                       g_collect_off.store(true);
                       edges_store()->mu.unlock();
                     });
      g_edges.store(st, std::memory_order_release);
    }
    return st;
  }();
  return e;
}

// True if the agent is connected now. Senders check it first, so what is
// pending waits for an agent (the stores are bounded) instead of being lost.
bool agent_connected() {
  std::lock_guard<std::mutex> lock(g->out_mu);
  return g->fd >= 0;
}

void send_span_parents() {
  Edges *store = g_edges.load(std::memory_order_acquire);
  if (!g || !store || !agent_connected()) return;
  std::vector<Edge> edges;
  {
    std::lock_guard<std::mutex> lock(store->mu);
    edges.swap(store->pending);
  }
  constexpr size_t kPerMessage = (wire::kMaxMessage - wire::kHeaderSize - wire::kSpanParentsFixedSize) / wire::kSpanParentSize;
  for (size_t lo = 0; lo < edges.size(); lo += kPerMessage) {
    const size_t n = std::min(kPerMessage, edges.size() - lo);
    Bytes msg;
    msg.buf.reserve(wire::kHeaderSize + wire::kSpanParentsFixedSize + n * wire::kSpanParentSize);
    put_header(msg, wire::kSpanParents, wire::kSpanParentsFixedSize + n * wire::kSpanParentSize);
    msg.u32(static_cast<uint32_t>(n));
    for (size_t i = lo; i < lo + n; i++) msg.raw(edges[i].data(), wire::kSpanParentSize);
    std::lock_guard<std::mutex> lock(g->out_mu);
    if (!send_locked(msg, /*wait=*/true)) store->dropped.fetch_add(n, std::memory_order_relaxed);
  }
}

// Sends the per-span range times the threads have moved to the store. A
// message that can't be sent is dropped (and counted).
void send_span_ranges() {
  SpanRangeStore *st = g_span_ranges.load(std::memory_order_acquire);
  Labels *L = labels();
  if (!g || !st || !L || !agent_connected()) return;
  std::vector<SpanRange> ranges;
  {
    std::lock_guard<std::mutex> lock(st->mu);
    ranges.swap(st->pending);
  }
  NvtxTimesMsg m;  // reuses the string and path tables
  std::unordered_map<uint32_t, uint32_t> path_index;
  uint32_t in_msg = 0;
  auto flush = [&] {
    if (m.record_count == 0) return;
    Bytes msg;
    const size_t payload_len = m.size() - wire::kHeaderSize;
    put_header(msg, wire::kSpanNvtxTimes, payload_len);
    msg.u32(m.string_count);
    msg.u32(m.path_count);
    msg.u32(m.record_count);
    msg.raw(m.strings.buf.data(), m.strings.buf.size());
    msg.raw(m.paths.buf.data(), m.paths.buf.size());
    msg.raw(m.records.buf.data(), m.records.buf.size());
    bool sent;
    {
      std::lock_guard<std::mutex> lock(g->out_mu);
      sent = send_locked(msg, /*wait=*/true);
    }
    if (!sent) st->dropped.fetch_add(in_msg, std::memory_order_relaxed);
    m = NvtxTimesMsg{};
    path_index.clear();
    in_msg = 0;
  };
  LabelChain chain;
  for (const SpanRange &r : ranges) {
    auto it = path_index.find(r.path);
    size_t need = wire::kSpanNvtxRecordSize;
    if (it == path_index.end()) {
      label_chain(r.path, &chain);
      if (chain.depth == 0) continue;
      need += 2 + 4 * static_cast<size_t>(chain.depth);
      for (int i = 0; i < chain.depth; i++)
        if (!m.string_index.count(chain.text[i])) need += 2 + chain.len[i];
    }
    if (m.size() + need > wire::kMaxMessage) {
      flush();
      it = path_index.end();
      label_chain(r.path, &chain);
    }
    uint32_t pidx;
    if (it != path_index.end()) {
      pidx = it->second;
    } else {
      uint32_t idx[wire::kMaxNvtxDepth];
      for (int i = 0; i < chain.depth; i++) idx[i] = m.add_string(chain.text[i], chain.len[i]);
      m.paths.u16(static_cast<uint16_t>(chain.depth));
      for (int i = 0; i < chain.depth; i++) m.paths.u32(idx[i]);
      pidx = m.path_count++;
      path_index.emplace(r.path, pidx);
    }
    m.records.raw(r.w, sizeof r.w);
    m.records.u32(pidx);
    m.records.u64(r.ranges);
    m.records.u64(r.ns);
    m.record_count++;
    in_msg++;
  }
  flush();
}

// --- timeline -------------------------------------------------------------------

std::atomic<uint64_t> g_timeline_dropped{0};  // events lost: ring full or agent busy

std::mutex g_drain_mu;  // one drainer at a time (timeline thread or exit); never taken by app threads
uint64_t g_last_clock_ms = 0;  // guarded by g_drain_mu

// A clock sample: CUPTI's clock read between two monotonic reads, the best
// (narrowest) of three, so a preempted read doesn't skew it.
void clock_sample(uint64_t *mono, uint64_t *gpu) {
  uint64_t best = UINT64_MAX;
  for (int i = 0; i < 3; i++) {
    uint64_t c = 0;
    const uint64_t m1 = monotonic_ns();
    cuptiGetTimestamp(&c);
    const uint64_t m2 = monotonic_ns();
    if (m2 - m1 < best) best = m2 - m1, *mono = m1 + (m2 - m1) / 2, *gpu = c;
  }
}

// Drains every thread's ring into Timeline messages and sends them; sends at
// least one message a second (an empty one carries the clock sample the
// agent needs to place kernels). Runs on the timeline thread, and once at
// exit (final).
void drain_timeline(bool final = false) {
  if (!g || !g_rings) return;
  std::lock_guard<std::mutex> drain_lock(g_drain_mu);
  if (g->disabled.load() && !final) return;  // exiting: on_exit drains last, then CUDA tears down
  Labels *L = labels();
  std::vector<ThreadRing *> rings;
  {
    std::lock_guard<std::mutex> lock(g_rings_mu);
    rings = *g_rings;
  }
  const bool connected = agent_connected();
  NvtxTimesMsg m;  // string and path tables
  std::unordered_map<uint32_t, uint32_t> path_index;
  uint32_t events = 0;
  auto flush = [&](bool force) {
    if (events == 0 && !force) return;
    uint64_t mono = 0, gpu = 0;
    clock_sample(&mono, &gpu);
    g_last_clock_ms = mono / 1000000;
    Bytes msg;
    const size_t payload = wire::kTimelineFixedSize + m.strings.buf.size() + m.paths.buf.size() + m.records.buf.size();
    msg.buf.reserve(wire::kHeaderSize + payload);
    put_header(msg, wire::kTimeline, payload);
    msg.u64(mono);
    msg.u64(gpu);
    msg.u64(g_timeline_dropped.load(std::memory_order_relaxed));
    msg.u32(m.string_count);
    msg.u32(m.path_count);
    msg.u32(events);
    msg.raw(m.strings.buf.data(), m.strings.buf.size());
    msg.raw(m.paths.buf.data(), m.paths.buf.size());
    msg.raw(m.records.buf.data(), m.records.buf.size());
    bool sent;
    {
      std::lock_guard<std::mutex> lock(g->out_mu);
      sent = send_locked(msg, /*wait=*/false);  // droppable, and counted: never wait
    }
    if (!sent) g_timeline_dropped.fetch_add(events, std::memory_order_relaxed);
    m = NvtxTimesMsg{};
    path_index.clear();
    events = 0;
  };
  LabelChain chain;
  std::vector<ThreadRing *> done;
  for (ThreadRing *r : rings) {
    const bool dead = r->dead.load(std::memory_order_acquire);
    const uint64_t h = r->head.load(std::memory_order_acquire);
    uint64_t t = r->tail.load(std::memory_order_relaxed);
    if (uint64_t d = r->dropped.exchange(0, std::memory_order_relaxed)) g_timeline_dropped.fetch_add(d);
    for (; t < h; t++) {
      const TimelineEvent e = r->ev[t & (kRingSize - 1)];
      if (!connected) {
        g_timeline_dropped.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      uint32_t pidx = wire::kNoPath;
      size_t need = wire::kTimelineEventSize;
      auto it = path_index.end();
      if (e.kind == wire::kEventRange && e.path != kRootPath && L) {
        it = path_index.find(e.path);
        if (it == path_index.end()) {
          label_chain(e.path, &chain);
          need += 2 + 4 * static_cast<size_t>(chain.depth);
          for (int i = 0; i < chain.depth; i++)
            if (!m.string_index.count(chain.text[i])) need += 2 + chain.len[i];
        }
      }
      if (wire::kHeaderSize + wire::kTimelineFixedSize + m.strings.buf.size() + m.paths.buf.size() +
              m.records.buf.size() + need >
          wire::kMaxMessage) {
        flush(false);
        if (e.kind == wire::kEventRange && e.path != kRootPath && L) {
          it = path_index.end();
          label_chain(e.path, &chain);
        }
      }
      if (e.kind == wire::kEventRange && e.path != kRootPath && L) {
        if (it != path_index.end()) {
          pidx = it->second;
        } else if (chain.depth > 0) {
          uint32_t idx[wire::kMaxNvtxDepth];
          for (int i = 0; i < chain.depth; i++) idx[i] = m.add_string(chain.text[i], chain.len[i]);
          m.paths.u16(static_cast<uint16_t>(chain.depth));
          for (int i = 0; i < chain.depth; i++) m.paths.u32(idx[i]);
          pidx = m.path_count++;
          path_index.emplace(e.path, pidx);
        }
      }
      Bytes &b = m.records;
      b.u32(r->tid);
      b.u32(e.kind);
      b.u32(pidx);
      b.u64(e.start);
      b.u64(e.end);
      b.raw(e.trace, 16);
      b.raw(&e.span, 8);
      events++;
    }
    r->tail.store(h, std::memory_order_release);
    if (dead && r->head.load(std::memory_order_acquire) == h) done.push_back(r);
  }
  flush(connected && events == 0 && monotonic_ns() / 1000000 - g_last_clock_ms >= 1000);
  if (!done.empty()) {  // threads that exited: their rings are empty now
    std::lock_guard<std::mutex> lock(g_rings_mu);
    for (ThreadRing *r : done) {
      g_rings->erase(std::remove(g_rings->begin(), g_rings->end(), r), g_rings->end());
      delete r;
    }
  }
}

constexpr int kTimelineIntervalMs = 25;

void *timeline_thread_main(void *) {
  while (!g->disabled.load(std::memory_order_relaxed)) {
    drain_timeline();
    timespec ts{0, kTimelineIntervalMs * 1000000L};
    nanosleep(&ts, nullptr);
  }
  return nullptr;
}

void debug_kernel(const char *name, uint64_t start, uint64_t end, uint32_t corr, uint32_t device,
                  const SpanCtx &span, bool linked, uint32_t path) {
  char ids[80] = "trace_id=- span_id=-";  // linked: 9 + 32 + 9 + 16 + NUL = 67 bytes
  if (linked) {
    uint8_t b[24];
    std::memcpy(b, span.w, sizeof b);
    int o = std::snprintf(ids, sizeof ids, "trace_id=");
    for (int i = 0; i < 16; i++) o += std::snprintf(ids + o, sizeof ids - o, "%02x", b[i]);
    o += std::snprintf(ids + o, sizeof ids - o, " span_id=");
    for (int i = 16; i < 24; i++) o += std::snprintf(ids + o, sizeof ids - o, "%02x", b[i]);
  }
  std::fprintf(g->debug, "kernel name=%s start_ns=%llu end_ns=%llu duration_ns=%llu correlation_id=%u device=%u %s",
               name ? name : "<unknown kernel>", static_cast<unsigned long long>(start),
               static_cast<unsigned long long>(end), static_cast<unsigned long long>(end - start), corr, device, ids);
  LabelChain chain;
  label_chain(path, &chain);
  if (chain.depth > 0) {
    std::fputs(" nvtx=\"", g->debug);
    for (int i = 0; i < chain.depth; i++)
      std::fprintf(g->debug, "%s%.*s", i ? " > " : "", static_cast<int>(chain.len[i]), chain.text[i]);
    std::fputc('"', g->debug);
  }
  std::fputc('\n', g->debug);
}

// ---------------------------------------------------------------------------
// CUPTI callbacks

bool cupti_ok(CUptiResult r, const char *what) {
  if (r == CUPTI_SUCCESS) return true;
  const char *msg = nullptr;
  cuptiGetResultString(r, &msg);
  log("%s failed: %s", what, msg ? msg : "unknown error");
  return false;
}
#define CUPTI_OK(call) cupti_ok((call), #call)

// Hot path: runs on the app's thread inside every kernel launch.
void CUPTIAPI on_api_callback(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *data) {
  const auto *cb = static_cast<const CUpti_CallbackData *>(data);
  if (cb->callbackSite == CUPTI_API_ENTER) record_launch(cb->correlationId);
}

void CUPTIAPI on_buffer_requested(uint8_t **buffer, size_t *size, size_t *max_records) {
  void *p = nullptr;
  if (posix_memalign(&p, 8, kActivityBufferSize) != 0) p = nullptr;
  *buffer = static_cast<uint8_t *>(p);
  *size = p ? kActivityBufferSize : 0;
  *max_records = 0;  // as many as fit
}

void CUPTIAPI on_buffer_completed(CUcontext ctx, uint32_t stream_id, uint8_t *buffer, size_t, size_t valid) {
  if (g && !g->disabled.load(std::memory_order_relaxed) && valid > 0) {
    std::lock_guard<std::mutex> lock(g->out_mu);
    const bool connected = g->fd >= 0;
    CUpti_Activity *rec = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &rec) == CUPTI_SUCCESS) {
      if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
      // CUpti_ActivityKernel4..13 all have these fields at the same offsets
      // (checked against the CUDA 13.4 headers), so the oldest layout still
      // shipped works with CUDA 11, 12 and 13.
      const auto *k = reinterpret_cast<const CUpti_ActivityKernel4 *>(rec);
      LaunchInfo li{};
      const bool found = lookup_launch(k->correlationId, &li);
      if (!found) li = LaunchInfo{};
      SpanCtx span = li.span;
      const uint32_t path = found ? li.path : kRootPath;
      const bool linked = found && span.valid();
      if (!linked) span = SpanCtx{};
      g->kernels.fetch_add(1, std::memory_order_relaxed);
      if (linked) g->kernels_linked.fetch_add(1, std::memory_order_relaxed);
      if (g->debug) debug_kernel(k->name, k->start, k->end, k->correlationId, k->deviceId, span, linked, path);
      if (connected) {
        add_kernel_locked(k->name, k->start, k->end, k->deviceId, span, path, k->contextId, k->streamId, li.tid,
                          li.launch_ns);
      } else {
        g->unsent.fetch_add(1, std::memory_order_relaxed);
      }
    }
    size_t dropped = 0;
    if (cuptiActivityGetNumDroppedRecords(ctx, stream_id, &dropped) == CUPTI_SUCCESS && dropped > 0)
      g->dropped.fetch_add(dropped, std::memory_order_relaxed);
    flush_batch_locked();
    if (g->debug) std::fflush(g->debug);
  }
  std::free(buffer);
}

void flush_activity(uint32_t flags) {
  std::lock_guard<std::mutex> lock(g->flush_mu);
  if (g->disabled.load(std::memory_order_relaxed)) return;  // exiting: CUDA may be torn down
  cuptiActivityFlushAll(flags);
}

CUpti_SubscriberHandle g_subscriber = nullptr;

// Turns the kernel launch hooks on or off.
void enable_launch_callbacks(uint32_t on) {
  const CUpti_CallbackId runtime_launches[] = {
      CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000,
      CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000,
      CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000,
      CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000,
#if CUDA_VERSION >= 11060
      CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060,
      CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060,
#endif
  };
  // Triton and other JIT kernels are launched through the driver API.
  const CUpti_CallbackId driver_launches[] = {
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
#if CUDA_VERSION >= 12000
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
#endif
  };
  for (CUpti_CallbackId id : runtime_launches)
    CUPTI_OK(cuptiEnableCallback(on, g_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, id));
  for (CUpti_CallbackId id : driver_launches)
    CUPTI_OK(cuptiEnableCallback(on, g_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id));
}

// Subscribes to CUPTI; with record, also starts recording. Idle, CUPTI is
// attached with nothing enabled.
bool start_cupti(bool record) {
  if (!CUPTI_OK(cuptiSubscribe(&g_subscriber, on_api_callback, nullptr))) return false;
  if (!CUPTI_OK(cuptiActivityRegisterCallbacks(on_buffer_requested, on_buffer_completed))) {
    cuptiUnsubscribe(g_subscriber);
    return false;
  }
  g_record_since_ns.store(monotonic_ns());
  g_recording.store(record);
  if (!record) return true;
  enable_launch_callbacks(1);
  if (!CUPTI_OK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL))) {
    cuptiUnsubscribe(g_subscriber);
    return false;
  }
  return true;
}

void send_span_parents();
void send_nvtx_times();
void send_span_ranges();

// Starts or stops recording. Runs on the flush thread only.
void set_recording(bool on) {
  if (recording() == on) return;
  {
    // flush_mu: not while the exit handler's last flush runs, nor after it
    // (CUDA may be torn down).
    std::lock_guard<std::mutex> lock(g->flush_mu);
    if (g->disabled.load(std::memory_order_relaxed)) return;
    if (on) {
      // CUPTI refused before (another profiler attached?): try again only
      // every 30 s, not at every check.
      static uint64_t retry_at_ms = 0;
      if (monotonic_ms() < retry_at_ms) return;
      enable_launch_callbacks(1);  // before the records, so no kernel arrives without its launch
      if (!CUPTI_OK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL))) {
        enable_launch_callbacks(0);
        retry_at_ms = monotonic_ms() + 30000;
        log("cannot start recording; trying again in 30 s");
        return;
      }
      const uint64_t now = monotonic_ns();
      g_record_since_ns.store(now);
      g_record_epoch.fetch_add(1);
      g_recording.store(true);
      if (g_timeline_on.load(std::memory_order_relaxed)) {
        ThreadRing *r = t_ring;
        if (r || (r = new_ring())) ring_push(r, wire::kEventRecord, kRootPath, now, 0, nullptr);
      }
    } else {
      CUPTI_OK(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
      enable_launch_callbacks(0);
      cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);  // the kernels still buffered
      g_recording.store(false);
      // Tell the agent's timeline that every request is over as far as we
      // know: nothing says when the threads leave their spans from here on.
      if (g_timeline_on.load(std::memory_order_relaxed)) {
        ThreadRing *r = t_ring;
        if (r || (r = new_ring())) ring_push(r, wire::kEventIdle, kRootPath, monotonic_ns(), 0, nullptr);
      }
    }
  }
  if (!on) {  // what was counted until now
    send_span_parents();
    send_nvtx_times();
    send_span_ranges();
  }
  log("%s", on ? "recording" : "idle (not recording)");
}

// ---------------------------------------------------------------------------
// Background thread (flush + reconnect), exit and fork handling

void *flush_thread_main(void *) {
  int since_flush = 0;
  while (!g->disabled.load(std::memory_order_relaxed)) {
    bool want;
    {
      std::lock_guard<std::mutex> lock(g->out_mu);
      if (since_flush == 0) connect_locked();
      want = read_control_locked();
    }
    set_recording(want);
    if (since_flush == 0 && recording()) {
      flush_activity(0);
      send_span_parents();
      send_nvtx_times();
      send_span_ranges();
    }
    // Control is read every kControlIntervalMs so a trigger takes effect
    // quickly; the rest runs every kFlushIntervalMs.
    since_flush = (since_flush + kControlIntervalMs) % kFlushIntervalMs;
    timespec ts{0, kControlIntervalMs * 1000000L};
    nanosleep(&ts, nullptr);
  }
  return nullptr;
}

bool start_thread(void *(*fn)(void *), const char *name) {
  // Block all signals in our thread so the app's signal handling is unaffected.
  sigset_t all, old;
  sigfillset(&all);
  pthread_sigmask(SIG_SETMASK, &all, &old);
  pthread_t thread;
  int rc = pthread_create(&thread, nullptr, fn, nullptr);
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  if (rc != 0) return false;
  pthread_setname_np(thread, name);
  pthread_detach(thread);
  return true;
}

bool start_flush_thread() { return start_thread(flush_thread_main, "warpspan"); }

// Runs on the exiting app thread: one last flush so short-lived processes are seen.
void on_exit() {
  if (!g || g->disabled.load()) return;
  {
    std::lock_guard<std::mutex> lock(g->out_mu);
    connect_locked();
  }
  {
    // Last flush; then stop the flush thread from calling CUPTI while CUDA's
    // own exit handlers and destructors run.
    std::lock_guard<std::mutex> lock(g->flush_mu);
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    g->disabled.store(true);
  }
  flush_thread_span_ranges();  // the exiting thread's own
  send_span_parents();
  send_nvtx_times();
  send_span_ranges();
  drain_timeline(/*final=*/true);
  log("exiting: %llu kernels, %llu linked to spans, %llu dropped, %llu not sent (no agent)",
      static_cast<unsigned long long>(g->kernels.load()), static_cast<unsigned long long>(g->kernels_linked.load()),
      static_cast<unsigned long long>(g->dropped.load()), static_cast<unsigned long long>(g->unsent.load()));
  if (SpanRangeStore *st = g_span_ranges.load(); st && st->dropped.load() > 0)
    log("%llu per-span NVTX range times dropped (agent busy or too many at once)",
        static_cast<unsigned long long>(st->dropped.load()));
  if (Edges *e = g_edges.load(); e && e->dropped.load() > 0)
    log("%llu span parent links dropped (agent busy or too many at once)",
        static_cast<unsigned long long>(e->dropped.load()));
  if (Labels *L = labels(); L && L->dropped.load() > 0)
    log("%llu NVTX range pushes recorded as \"(more NVTX labels)\": more than %u distinct label paths",
        static_cast<unsigned long long>(L->dropped.load()), L->max_paths - 1);
}

void on_fork_child() {
  // The background thread does not exist in the child and CUDA can't be used
  // after fork; stop, and don't share the parent's socket.
  if (!g) return;
  g->disabled.store(true);
  g_timeline_on.store(false);
  if (g->fd >= 0) close(g->fd);
  g->fd = -1;
}

}  // namespace

// ---------------------------------------------------------------------------
// Exported API

WARPSPAN_EXPORT uint32_t warpspan_abi_version(void) { return WARPSPAN_ABI_VERSION; }

// Whether kernels launched now are recorded: 0 while the library is idle
// (recording on demand) or switched off (WARPSPAN_DISABLE, CUPTI failed, a
// forked child). Bridges mark only spans that start while it is 1.
WARPSPAN_EXPORT int warpspan_recording(void) { return collecting() ? 1 : 0; }

// Idle from the moment the library is loaded when started with
// WARPSPAN_RECORD=triggered, so that spans opened before the first CUDA call
// aren't marked as having a profile.
__attribute__((constructor)) static void start_idle_if_triggered() {
  if (const char *v = std::getenv("WARPSPAN_RECORD"); v && std::strcmp(v, "triggered") == 0) g_recording.store(false);
}

WARPSPAN_EXPORT void warpspan_set_span(const uint8_t *trace_id, const uint8_t *span_id) {
  SpanCtx s{};
  if (trace_id && span_id) {
    std::memcpy(&s.w[0], trace_id, 16);
    std::memcpy(&s.w[2], span_id, 8);
  }
  if (!s.valid()) s = SpanCtx{};
  if (s.w[2] != t_span.w[2] || s.w[0] != t_span.w[0] || s.w[1] != t_span.w[1]) {
    // Idle too: a thread in a span has its ring before a recording starts,
    // so its first launch then doesn't allocate one.
    if (!t_ring && g_timeline_on.load(std::memory_order_relaxed)) new_ring();
    flush_thread_span_ranges();
    timeline_push(wire::kEventSpan, kRootPath, monotonic_ns(), 0, s.w);
  }
  t_span = s;
}

WARPSPAN_EXPORT void warpspan_span_parent(const uint8_t *trace_id, const uint8_t *span_id,
                                          const uint8_t *parent_span_id) {
  if (!trace_id || !span_id || !parent_span_id || !collecting()) return;  // disabled, exiting, a forked child
  Edges *store = edges_store();
  if (!store) return;
  Edge e;
  std::memcpy(e.data(), trace_id, 16);
  std::memcpy(e.data() + 2, span_id, 8);
  std::memcpy(e.data() + 3, parent_span_id, 8);
  if ((e[0] | e[1]) == 0 || e[2] == 0 || e[3] == 0 || e[2] == e[3]) return;
  // Bridges call this when a span becomes current, which can repeat (asyncio
  // switches back and forth): skip the edge this thread sent last.
  thread_local uint64_t last_span = 0;
  if (e[2] == last_span) return;
  std::lock_guard<std::mutex> lock(store->mu);
  if (store->pending.size() >= (g_ready_for_stores() ? kMaxPendingEdges : kMaxPendingBeforeInit)) {
    store->dropped.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  store->pending.push_back(e);
  last_span = e[2];
}

// For tests: per-span range times moved to the store and not yet sent, one
// "<span_id hex> outer > inner<TAB>ranges<TAB>ns" line each.
WARPSPAN_EXPORT int warpspan_span_nvtx_pending(char *buf, size_t size) {
  SpanRangeStore *st = span_range_store();
  if (!st || !labels()) return -1;
  std::vector<SpanRange> copy;
  {
    std::lock_guard<std::mutex> lock(st->mu);
    copy = st->pending;
  }
  if (buf && size) buf[0] = '\0';
  size_t o = 0;
  LabelChain chain;
  for (const SpanRange &r : copy) {
    uint8_t sid[8];
    std::memcpy(sid, &r.w[2], 8);
    char line[64];
    std::snprintf(line, sizeof line, "%02x%02x%02x%02x%02x%02x%02x%02x ", sid[0], sid[1], sid[2], sid[3], sid[4],
                  sid[5], sid[6], sid[7]);
    label_chain(r.path, &chain);
    for (int i = 0; buf && i <= chain.depth + 1 && o + 1 < size; i++) {
      int w = i == 0 ? std::snprintf(buf + o, size - o, "%s", line)
              : i <= chain.depth
                  ? std::snprintf(buf + o, size - o, "%s%.*s", i > 1 ? " > " : "", static_cast<int>(chain.len[i - 1]),
                                  chain.text[i - 1])
                  : std::snprintf(buf + o, size - o, "\t%llu\t%llu\n", static_cast<unsigned long long>(r.ranges),
                                  static_cast<unsigned long long>(r.ns));
      if (w < 0) break;
      o = std::min(size - 1, o + static_cast<size_t>(w));
    }
  }
  return static_cast<int>(copy.size());
}

// For tests: copies up to max pending edges (32 bytes each: trace_id, span_id,
// parent_span_id) to out without removing them. Returns how many are pending.
WARPSPAN_EXPORT int warpspan_span_parents_pending(uint8_t *out, size_t max) {
  Edges *store = edges_store();
  if (!store) return -1;
  std::lock_guard<std::mutex> lock(store->mu);
  for (size_t i = 0; out && i < std::min(max, store->pending.size()); i++)
    std::memcpy(out + 32 * i, store->pending[i].data(), 32);
  return static_cast<int>(store->pending.size());
}

WARPSPAN_EXPORT int warpspan_get_span(uint8_t *trace_id, uint8_t *span_id) {
  const SpanCtx s = t_span;
  if (trace_id) std::memcpy(trace_id, &s.w[0], 16);
  if (span_id) std::memcpy(span_id, &s.w[2], 8);
  return s.valid() ? 1 : 0;
}

WARPSPAN_EXPORT void warpspan_flush(void) {
  if (!g_ready.load(std::memory_order_acquire) || g->disabled.load()) return;
  {
    std::lock_guard<std::mutex> lock(g->out_mu);
    connect_locked();
  }
  flush_activity(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  flush_thread_span_ranges();  // the calling thread's
  send_span_parents();
  send_nvtx_times();
  send_span_ranges();
}

namespace {
warpspan_python_api g_py{};  // set by warpspan_python_watch; read by the watcher

// Called by CPython on the thread whose context switched, with its thread
// state attached. It can run while an exception passes through Context.run,
// so it saves and restores the current exception around its own C API calls.
int on_python_context_switch(int event, void *) {
  constexpr int kContextSwitched = 1;  // Py_CONTEXT_SWITCHED
  if (event != kContextSwitched) return 0;
  void *exception = g_py.get_raised_exception();
  SpanCtx s{};
  void *value = nullptr;
  if (g_py.contextvar_get(g_py.contextvar, nullptr, &value) == 0 && value) {
    if (g_py.bytes_size(value) == 24) {
      if (const char *bytes = g_py.bytes_as_string(value)) std::memcpy(s.w, bytes, 24);
    }
    g_py.dec_ref(value);
  }
  if (!s.valid()) s = SpanCtx{};
  if (s.w[2] != t_span.w[2] || s.w[0] != t_span.w[0] || s.w[1] != t_span.w[1]) {
    // Idle too: a thread in a span has its ring before a recording starts,
    // so its first launch then doesn't allocate one.
    if (!t_ring && g_timeline_on.load(std::memory_order_relaxed)) new_ring();
    flush_thread_span_ranges();
    timeline_push(wire::kEventSpan, kRootPath, monotonic_ns(), 0, s.w);
  }
  t_span = s;
  g_py.set_raised_exception(exception);  // also drops any error raised above
  return 0;
}
}  // namespace

WARPSPAN_EXPORT int warpspan_python_watch(const warpspan_python_api *api) {
  if (g_py.contextvar && g_py.contextvar != api->contextvar) return -1;  // another interpreter
  if (!g_py.contextvar) api->inc_ref(api->contextvar);  // kept for the life of the process
  g_py = *api;
  return g_py.add_watcher(on_python_context_switch);
}

// Called by the CUDA driver. Return 1 on success. We always return 1: if
// profiling can't start, the app must keep running unaffected.
WARPSPAN_EXPORT int InitializeInjection(void) {
  static std::atomic<bool> initialized{false};
  if (initialized.exchange(true)) return 1;

  g_quiet = env_true("WARPSPAN_QUIET");
  if (env_true("WARPSPAN_DISABLE")) {
    g_collect_off.store(true);
    log("disabled by WARPSPAN_DISABLE");
    return 1;
  }

  // mmap: page-aligned (slots are cache-line aligned) and zero, and pages are
  // only touched as correlation ids reach them.
  void *slots = mmap(nullptr, kLaunchSlots * sizeof(LaunchSlot), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  g_launches = slots == MAP_FAILED ? nullptr : static_cast<LaunchSlot *>(slots);
  g = new (std::nothrow) State();
  if (!g || !g_launches) {
    log("out of memory; profiling disabled");
    g = nullptr;
    return 1;
  }

  const char *sock = std::getenv("WARPSPAN_SOCKET");
  g->socket_path = sock ? sock : kDefaultSocket;
  if (g->socket_path.size() >= sizeof(sockaddr_un::sun_path)) {
    log("WARPSPAN_SOCKET path too long (max %zu bytes); not sending", sizeof(sockaddr_un::sun_path) - 1);
    g->socket_path.clear();
  }
  if (const char *path = std::getenv("WARPSPAN_DEBUG_FILE")) {
    g->debug = std::strcmp(path, "-") == 0 ? stderr : std::fopen(path, "ae");
    if (!g->debug) log("cannot open WARPSPAN_DEBUG_FILE %s: %s", path, std::strerror(errno));
  }
  g->hello = build_hello();

  // WARPSPAN_RECORD=triggered: idle until the agent asks for a recording.
  if (const char *v = std::getenv("WARPSPAN_RECORD")) g_start_idle = std::strcmp(v, "triggered") == 0;
  if (!start_cupti(!g_start_idle)) {
    log("CUPTI setup failed; profiling disabled for pid %d", static_cast<int>(getpid()));
    g->disabled.store(true);
    g_collect_off.store(true);
    return 1;
  }
  pthread_atfork(nullptr, nullptr, on_fork_child);
  std::atexit(on_exit);
  edges_store();  // created here, not first inside a bridge call racing a fork()
  span_range_store();
  // Timeline events (ADR 0004): on unless WARPSPAN_TIMELINE=0.
  if (const char *v = std::getenv("WARPSPAN_TIMELINE"); !v || env_true("WARPSPAN_TIMELINE")) {
    g_rings = new (std::nothrow) std::vector<ThreadRing *>();
    if (g_rings && pthread_key_create(&g_ring_key, [](void *p) {
          static_cast<ThreadRing *>(p)->dead.store(true, std::memory_order_release);
          t_ring = nullptr;
        }) == 0 &&
        start_thread(timeline_thread_main, "warpspan-tl")) {
      g_timeline_on.store(true);
    } else {
      log("could not start the timeline thread; timeline events off");
    }
  }
  if (!start_flush_thread()) log("could not start background thread; kernels are sent only when buffers fill");

  g_ready.store(true, std::memory_order_release);
  log("loaded (pid %d, agent socket %s%s)", static_cast<int>(getpid()),
      g->socket_path.empty() ? "<none>" : g->socket_path.c_str(),
      g_start_idle ? "; idle until the agent asks for a recording" : "");
  return 1;
}

// Called by NVTX when NVTX_INJECTION64_PATH points at this library: once per
// module that uses NVTX (each shared library or executable compiled with the
// header-only NVTX keeps its own state; TensorRT and the app both call this).
// Return 1 to attach to that module.
namespace {
std::mutex g_nvtx_init_mu;  // file scope: also held across fork()
}

WARPSPAN_EXPORT int InitializeInjectionNvtx2(NvtxGetExportTableFunc_t get_export_table) {
  std::lock_guard<std::mutex> init_lock(g_nvtx_init_mu);
  static bool first = true, disabled = false;
  const bool is_first = first;
  if (first) {
    // Environment read once: later modules can initialise on any thread, long
    // after startup, when getenv() would race with the app's setenv().
    first = false;
    g_quiet = env_true("WARPSPAN_QUIET");
    disabled = env_true("WARPSPAN_DISABLE");
    if (disabled) g_collect_off.store(true);
    if (!disabled) {
      edges_store();
      span_range_store();
      auto *store = new (std::nothrow) Labels();
      if (store) {
        if (const char *v = std::getenv("WARPSPAN_NVTX_MAX_LABELS")) {
          long n = std::strtol(v, nullptr, 10);
          if (n > 0 && n < (1L << 24)) store->max_paths = static_cast<uint32_t>(n) + 1;  // + the root
        }
        if (const char *v = std::getenv("WARPSPAN_NVTX_MAX_CHILDREN")) {
          long n = std::strtol(v, nullptr, 10);
          if (n > 0 && n < (1L << 24)) store->max_children = static_cast<uint32_t>(n);
        }
        // calloc: pages are only touched as paths get ids.
        store->capacity = 2 * store->max_paths;
        store->ranges = static_cast<std::atomic<uint64_t> *>(std::calloc(store->capacity, sizeof(std::atomic<uint64_t>)));
        store->time_ns = static_cast<std::atomic<uint64_t> *>(std::calloc(store->capacity, sizeof(std::atomic<uint64_t>)));
        if (!store->ranges || !store->time_ns) {
          std::free(store->ranges);
          std::free(store->time_ns);
          store->ranges = store->time_ns = nullptr;
          log("out of memory for NVTX range times; recording labels only");
        }
        store->nodes.push_back(LabelNode{kRootPath, false, std::string(kKeyPrefix, '\0')});
        g_labels_ptr.store(store, std::memory_order_release);
        // A child forked while another thread holds a lock would block on its
        // first range: hold both locks across fork().
        auto unlock_all = [] {
          Labels *L = labels();
          L->reg_mu.unlock();
          L->mu.unlock();
          g_nvtx_init_mu.unlock();
        };
        pthread_atfork(
            [] {
              g_nvtx_init_mu.lock();
              Labels *L = labels();
              L->mu.lock();
              L->reg_mu.lock();
            },
            unlock_all, unlock_all);
      }
    }
  }
  if (disabled || !labels() || !get_export_table) return 0;
  const auto *cb = static_cast<const NvtxExportTableCallbacks *>(get_export_table(NVTX_ETID_CALLBACKS));
  if (!cb || cb->struct_size < sizeof(NvtxExportTableCallbacks) || !cb->GetModuleFunctionTable) return 0;

  auto set = [](NvtxFunctionTable table, unsigned size, unsigned id, auto fn) {
    if (id < size && table[id]) *table[id] = reinterpret_cast<NvtxFunctionPointer>(fn);
  };
  NvtxFunctionTable core = nullptr, core2 = nullptr;
  unsigned core_size = 0, core2_size = 0;
  if (!cb->GetModuleFunctionTable(NVTX_CB_MODULE_CORE, &core, &core_size) || !core) return 0;
  set(core, core_size, NVTX_CBID_CORE_RangePushEx, on_nvtx_range_push_ex);
  set(core, core_size, NVTX_CBID_CORE_RangePushA, on_nvtx_range_push_a);
  set(core, core_size, NVTX_CBID_CORE_RangePushW, on_nvtx_range_push_w);
  set(core, core_size, NVTX_CBID_CORE_RangePop, on_nvtx_range_pop);
  if (cb->GetModuleFunctionTable(NVTX_CB_MODULE_CORE2, &core2, &core2_size) && core2) {
    set(core2, core2_size, NVTX_CBID_CORE2_DomainRangePushEx, on_nvtx_domain_range_push_ex);
    set(core2, core2_size, NVTX_CBID_CORE2_DomainRangePop, on_nvtx_domain_range_pop);
    set(core2, core2_size, NVTX_CBID_CORE2_DomainCreateA, on_nvtx_domain_create_a);
    set(core2, core2_size, NVTX_CBID_CORE2_DomainCreateW, on_nvtx_domain_create_w);
    set(core2, core2_size, NVTX_CBID_CORE2_DomainRegisterStringA, on_nvtx_register_string_a);
    set(core2, core2_size, NVTX_CBID_CORE2_DomainRegisterStringW, on_nvtx_register_string_w);
  }
  if (const auto *vi = static_cast<const NvtxExportTableVersionInfo *>(get_export_table(NVTX_ETID_VERSIONINFO)))
    if (vi->struct_size >= sizeof(NvtxExportTableVersionInfo) && vi->SetInjectionNvtxVersion)
      vi->SetInjectionNvtxVersion(NVTX_VERSION);
  if (is_first) log("recording NVTX ranges as labels");
  return 1;
}

// For tests: the calling thread's open NVTX ranges as "outer > inner", written
// to buf (NUL-terminated, truncated to size). Returns the depth, or -1 when
// NVTX isn't routed to this library.
WARPSPAN_EXPORT int warpspan_nvtx_labels(char *buf, size_t size) {
  if (!labels()) return -1;
  LabelChain chain;
  label_chain(t_path, &chain);
  size_t o = 0;
  if (buf && size) buf[0] = '\0';
  for (int i = 0; buf && i < chain.depth && o + 1 < size; i++) {
    int n = std::snprintf(buf + o, size - o, "%s%.*s", i ? " > " : "", static_cast<int>(chain.len[i]), chain.text[i]);
    if (n < 0) break;
    o = std::min(size - 1, o + static_cast<size_t>(n));
  }
  return chain.depth;
}

// For tests: ranges popped and self time per label path since the last send,
// one "outer > inner<TAB>ranges<TAB>ns" line each, written to buf. Returns
// the number of paths, or -1 when NVTX isn't routed here or times are off.
WARPSPAN_EXPORT int warpspan_nvtx_times(char *buf, size_t size) {
  Labels *L = labels();
  if (!L || !L->ranges) return -1;
  uint32_t n;
  {
    std::lock_guard<std::mutex> lock(L->mu);
    n = static_cast<uint32_t>(std::min<size_t>(L->nodes.size(), L->capacity));
  }
  if (buf && size) buf[0] = '\0';
  size_t o = 0;
  int paths = 0;
  LabelChain chain;
  for (uint32_t id = 1; id < n; id++) {
    const uint64_t r = L->ranges[id].load(std::memory_order_relaxed);
    if (r == 0) continue;
    paths++;
    label_chain(id, &chain);
    for (int i = 0; buf && i <= chain.depth && o + 1 < size; i++) {
      int w = i < chain.depth ? std::snprintf(buf + o, size - o, "%s%.*s", i ? " > " : "",
                                              static_cast<int>(chain.len[i]), chain.text[i])
                              : std::snprintf(buf + o, size - o, "\t%llu\t%llu\n", static_cast<unsigned long long>(r),
                                              static_cast<unsigned long long>(L->time_ns[id].load()));
      if (w < 0) break;
      o = std::min(size - 1, o + static_cast<size_t>(w));
    }
  }
  return paths;
}
