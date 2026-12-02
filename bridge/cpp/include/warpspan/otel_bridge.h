// Warpspan span bridge for OpenTelemetry C++.
//
// Call warpspan::otel::Install() once at startup, before other threads use
// OpenTelemetry (the API only allows replacing the runtime context storage
// then). It installs a storage that wraps the default thread-local one: after
// every Attach/Detach it hands the now-current span to libwarpspan.so, which
// tags the CUDA kernels launched on this thread with it.
//
// Spans are tracked per thread, so coroutines or fibers that switch spans
// without Attach/Detach get kernels attributed to the last attached span.
//
// Parent spans: the first time a span is attached on a thread while another
// span of the same trace is current, it is reported as that span's child, so
// the agent counts its kernels in the parent too. That is how spans nest when
// they are started and made active on the same thread (the usual StartSpan +
// WithActiveSpan); a span started with an explicit parent and attached under a
// different one is attributed to the one it was attached under. Attaching a
// span again later (a parent re-attached inside a child's scope) reports
// nothing, so that can't make a cycle.
//
// Header-only. Needs the opentelemetry-cpp API headers, and -ldl on glibc
// older than 2.34.
#pragma once

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "opentelemetry/context/runtime_context.h"
#include "opentelemetry/nostd/shared_ptr.h"
#include "opentelemetry/trace/context.h"
#include "opentelemetry/trace/span.h"

namespace warpspan {
namespace otel {

// Must match WARPSPAN_ABI_VERSION in capture/include/warpspan.h.
constexpr uint32_t kAbiVersion = 1;

// Span attribute Grafana needs to offer "Profiles for this span".
constexpr const char *kProfileIdAttribute = "pyroscope.profile.id";

namespace detail {

using SetSpanFn = void (*)(const uint8_t *trace_id, const uint8_t *span_id);
using SpanParentFn = void (*)(const uint8_t *trace_id, const uint8_t *span_id, const uint8_t *parent_span_id);
using RecordingFn = int (*)();

// The sampled, local span in context, or an invalid SpanContext.
inline opentelemetry::trace::SpanContext LocalSpan(const opentelemetry::context::Context &context) noexcept {
  namespace trace = opentelemetry::trace;
  // Read the value directly: trace::GetSpan() allocates a placeholder span
  // when there is none, which happens on every return to the root.
  const opentelemetry::context::ContextValue value = context.GetValue(trace::kSpanKey);
  const auto *span = opentelemetry::nostd::get_if<opentelemetry::nostd::shared_ptr<trace::Span>>(&value);
  if (!span || !*span) return trace::SpanContext::GetInvalid();
  trace::SpanContext sc = (*span)->GetContext();
  if (!sc.IsValid() || !sc.IsSampled() || sc.IsRemote()) return trace::SpanContext::GetInvalid();
  return sc;
}

// Forwards to the default storage and publishes the current span after each
// change. Only sampled, local spans are published: unsampled spans never reach
// the trace backend and a remote parent belongs to another service.
class ContextStorage final : public opentelemetry::context::RuntimeContextStorage {
 public:
  ContextStorage(SetSpanFn set_span, SpanParentFn span_parent, RecordingFn recording = nullptr) noexcept
      : inner_(new opentelemetry::context::ThreadLocalContextStorage()),
        set_span_(set_span),
        span_parent_(span_parent),
        recording_(recording) {}

  opentelemetry::context::Context GetCurrent() noexcept override { return inner_->GetCurrent(); }

  opentelemetry::nostd::unique_ptr<opentelemetry::context::Token> Attach(
      const opentelemetry::context::Context &context) noexcept override {
    // Only on a span's first attach on this thread is the current span read.
    opentelemetry::trace::SpanContext before = opentelemetry::trace::SpanContext::GetInvalid();
    bool first = false;
    if (span_parent_) {
      const opentelemetry::trace::SpanContext sc = LocalSpan(context);
      if (sc.IsValid() && !Seen(sc.span_id())) {
        first = true;
        before = LocalSpan(inner_->GetCurrent());
      }
    }
    auto token = inner_->Attach(context);
    Publish(context, /*tag=*/true, first ? &before : nullptr);
    return token;
  }

  bool Detach(opentelemetry::context::Token &token) noexcept override {
    bool ok = inner_->Detach(token);
    Publish(inner_->GetCurrent(), /*tag=*/false);
    return ok;
  }

  // Remembers the last spans attached on this thread; true if span_id is one.
  static bool Seen(const opentelemetry::trace::SpanId &span_id) noexcept {
    constexpr int kRecent = 16;
    static thread_local opentelemetry::trace::SpanId recent[kRecent];
    static thread_local int next = 0;
    for (const auto &r : recent)
      if (r == span_id) return true;
    recent[next] = span_id;
    next = (next + 1) % kRecent;
    return false;
  }

  void Publish(const opentelemetry::context::Context &context, bool tag,
               const opentelemetry::trace::SpanContext *before = nullptr) noexcept {
    namespace trace = opentelemetry::trace;
    // Read the value directly: trace::GetSpan() allocates a placeholder span
    // when there is none, which happens on every return to the root.
    const opentelemetry::context::ContextValue value = context.GetValue(trace::kSpanKey);
    const auto *span = opentelemetry::nostd::get_if<opentelemetry::nostd::shared_ptr<trace::Span>>(&value);
    if (!span || !*span) {
      set_span_(nullptr, nullptr);
      return;
    }
    const trace::SpanContext sc = (*span)->GetContext();
    if (!sc.IsValid() || !sc.IsSampled() || sc.IsRemote()) {
      set_span_(nullptr, nullptr);
      return;
    }
    set_span_(sc.trace_id().Id().data(), sc.span_id().Id().data());
    if (before && before->IsValid() && before->trace_id() == sc.trace_id() && before->span_id() != sc.span_id())
      span_parent_(sc.trace_id().Id().data(), sc.span_id().Id().data(), before->span_id().Id().data());

    // Tag each span once per thread: SetAttribute on an SDK span takes a lock,
    // and the same span is re-attached whenever only other context values change.
    // Not while the library is idle (recording on demand): the span then has
    // no profile, and Grafana offers one for every span with this attribute.
    static thread_local trace::SpanId last_tagged;
    if (tag && sc.span_id() != last_tagged && (*span)->IsRecording() && (!recording_ || recording_())) {
      char hex[16];
      sc.span_id().ToLowerBase16(hex);
      (*span)->SetAttribute(kProfileIdAttribute, opentelemetry::nostd::string_view(hex, sizeof(hex)));
      last_tagged = sc.span_id();
    }
  }

 private:
  opentelemetry::nostd::shared_ptr<RuntimeContextStorage> inner_;
  SetSpanFn set_span_;
  SpanParentFn span_parent_;  // null with libraries older than warpspan_span_parent
  RecordingFn recording_;     // null with libraries older than warpspan_recording
};

}  // namespace detail

// Installs the bridge. The library is library_path or $CUDA_INJECTION64_PATH.
// It must be the same file CUDA loads (CUDA_INJECTION64_PATH): dlopen() then
// returns that copy, so both share one thread-local. Returns false, logs why to
// stderr and changes nothing if the library is missing or has another ABI
// version; returns false silently if no path is given or set.
inline bool Install(const char *library_path = nullptr) noexcept {
  namespace context = opentelemetry::context;
  static std::mutex mu;
  static bool installed = false;
  std::lock_guard<std::mutex> lock(mu);
  if (installed) return true;

  const char *path = library_path ? library_path : std::getenv("CUDA_INJECTION64_PATH");
  if (!path || !*path) return false;
  void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    std::fprintf(stderr, "warpspan: cannot load %s: %s; span bridge disabled\n", path, dlerror());
    return false;
  }
  auto abi_version = reinterpret_cast<uint32_t (*)()>(dlsym(lib, "warpspan_abi_version"));
  auto set_span = reinterpret_cast<detail::SetSpanFn>(dlsym(lib, "warpspan_set_span"));
  const uint32_t abi = abi_version ? abi_version() : 0;
  if (!set_span || abi != kAbiVersion) {
    std::fprintf(stderr, "warpspan: %s: ABI version %u, bridge expects %u; span bridge disabled\n", path, abi,
                 kAbiVersion);
    dlclose(lib);
    return false;
  }

  // ThreadLocalContextStorage keeps its stack in one static thread_local, so
  // the new storage sees what the default one already holds.
  auto span_parent = reinterpret_cast<detail::SpanParentFn>(dlsym(lib, "warpspan_span_parent"));  // optional
  auto recording = reinterpret_cast<detail::RecordingFn>(dlsym(lib, "warpspan_recording"));  // optional
  auto *storage = new detail::ContextStorage(set_span, span_parent, recording);
  context::RuntimeContext::SetRuntimeContextStorage(
      opentelemetry::nostd::shared_ptr<context::RuntimeContextStorage>(storage));
  storage->Publish(context::RuntimeContext::GetCurrent(), /*tag=*/false);  // a span may be active here
  installed = true;
  return true;
}

}  // namespace otel
}  // namespace warpspan
