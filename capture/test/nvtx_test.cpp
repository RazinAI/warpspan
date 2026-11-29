// Checks the NVTX side of libwarpspan.so without a GPU: NVTX routes ranges to
// the library (NVTX_INJECTION64_PATH), and warpspan_nvtx_labels reports the
// calling thread's label path. Run through `make test` in capture/.
#include <nvtx3/nvToolsExt.h>

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>

using labels_fn = int (*)(char *, size_t);
labels_fn g_labels;
int g_failures = 0;

void expect(const char *what, const char *want, int want_depth) {
  char buf[512];
  int depth = g_labels(buf, sizeof buf);
  if (depth != want_depth || std::strcmp(buf, want) != 0) {
    std::fprintf(stderr, "FAIL %s: got depth %d \"%s\", want depth %d \"%s\"\n", what, depth, buf, want_depth, want);
    g_failures++;
  }
}

void push_ex(const char *message) {
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = message;
  nvtxRangePushEx(&attr);
}

// Pushes a range from a static destructor, after the main thread's TLS
// destructors ran (glibc runs those first in exit()). Must not touch freed TLS.
struct PushAtExit {
  ~PushAtExit() {
    nvtxRangePushA("from a static destructor");
    nvtxRangePop();
  }
} g_push_at_exit;

int main(int argc, char **argv) {
  const char *lib = std::getenv("NVTX_INJECTION64_PATH");
  if (!lib) {
    std::fprintf(stderr, "set NVTX_INJECTION64_PATH to libwarpspan.so\n");
    return 2;
  }
  // The first NVTX call loads the library; dlopen then returns the same copy.
  nvtxRangePushA("outer");
  void *h = dlopen(lib, RTLD_NOW | RTLD_NOLOAD);
  g_labels = h ? reinterpret_cast<labels_fn>(dlsym(h, "warpspan_nvtx_labels")) : nullptr;
  if (!g_labels) {
    std::fprintf(stderr, "FAIL: warpspan_nvtx_labels not found in %s\n", lib);
    return 1;
  }

  if (argc > 1 && std::strcmp(argv[1], "cap") == 0) {
    // WARPSPAN_NVTX_MAX_LABELS=2: "outer" and one more label path fit.
    nvtxRangePushA("a");
    expect("cap: second path recorded", "outer > a", 2);
    nvtxRangePop();
    nvtxRangePushA("b");
    expect("cap: past the cap, new labels share one node", "outer > (more NVTX labels)", 2);
    nvtxRangePushA("c");
    expect("cap: no nested overflow nodes", "outer > (more NVTX labels)", 2);
    nvtxRangePop();
    nvtxRangePop();
    nvtxRangePushA("d");
    expect("cap: same overflow node again", "outer > (more NVTX labels)", 2);
    nvtxRangePop();
    nvtxRangePushA("a");
    expect("cap: known paths still work", "outer > a", 2);
    nvtxRangePop();
    nvtxRangePop();
    expect("cap: empty", "", 0);
    std::printf(g_failures ? "nvtx cap test FAILED\n" : "nvtx cap test ok\n");
    return g_failures ? 1 : 0;
  }

  if (argc > 1 && std::strcmp(argv[1], "mask") == 0) {
    // WARPSPAN_NVTX_MAX_CHILDREN=3: once a parent has 3 children, a new label
    // loses its last number if 8 siblings look the same that way; once it has
    // 12, all its numbers. Labels that only contain a number stay apart.
    const char *steps[][2] = {
        {"a s1 f1", "a s1 f1"}, {"a s1 f2", "a s1 f2"}, {"a s1 f3", "a s1 f3"}, {"a s1 f4", "a s1 f4"},
        {"a s1 f5", "a s1 f5"}, {"a s1 f6", "a s1 f6"}, {"a s1 f7", "a s1 f7"}, {"a s1 f8", "a s1 f8"},
        {"a s1 f9", "a s1 f#"},     // 8 siblings mask to "a s1 f#"
        {"a s2 f10", "a s2 f10"},   // no sibling looks like "a s2 f#" yet
        {"conv2d", "conv2d"},       {"conv3d", "conv3d"},  // one look-alike only
        {"a s3 f11", "a s# f#"},    // 12 children: all numbers
        {"a s4 f12", "a s# f#"},    {"a s1 f99", "a s1 f#"}, {"a s1 f2", "a s1 f2"},  // existing nodes
    };
    for (const auto &st : steps) {
      nvtxRangePushA(st[0]);
      char want[64];
      std::snprintf(want, sizeof want, "outer > %s", st[1]);
      expect(st[0], want, 2);
      nvtxRangePop();
    }
    std::printf(g_failures ? "nvtx mask test FAILED\n" : "nvtx mask test ok\n");
    return g_failures ? 1 : 0;
  }

  if (argc > 1 && std::strcmp(argv[1], "times") == 0) {
    auto times = reinterpret_cast<int (*)(char *, size_t)>(dlsym(h, "warpspan_nvtx_times"));
    if (!times) {
      std::fprintf(stderr, "FAIL: warpspan_nvtx_times not found\n");
      return 1;
    }
    auto sleep_ms = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
    using clock = std::chrono::steady_clock;
    auto ns_since = [](clock::time_point t) {
      return static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t).count());
    };
    unsigned long long wall = 0, inner_wall = 0;  // measured around the ranges
    for (int i = 0; i < 2; i++) {
      const auto t0 = clock::now();
      nvtxRangePushA("stage");
      sleep_ms(20);
      const auto t1 = clock::now();
      nvtxRangePushA("inner");
      sleep_ms(10);
      nvtxRangePop();
      inner_wall += ns_since(t1);
      nvtxRangePop();
      wall += ns_since(t0);
    }
    char buf[1024];
    int n = times(buf, sizeof buf);
    // Paths with popped ranges: outer > stage and outer > stage > inner ("outer" is still open).
    unsigned long long stage_r = 0, stage_ns = 0, inner_r = 0, inner_ns = 0;
    for (char *line = std::strtok(buf, "\n"); line; line = std::strtok(nullptr, "\n")) {
      char path[256];
      unsigned long long r, ns;
      if (std::sscanf(line, "%255[^\t]\t%llu\t%llu", path, &r, &ns) != 3) continue;
      if (std::strcmp(path, "outer > stage") == 0) stage_r = r, stage_ns = ns;
      if (std::strcmp(path, "outer > stage > inner") == 0) inner_r = r, inner_ns = ns;
    }
    const unsigned long long ms = 1000000;
    if (n != 2 || stage_r != 2 || inner_r != 2) {
      std::fprintf(stderr, "FAIL times: %d paths, stage %llu ranges, inner %llu ranges\n", n, stage_r, inner_r);
      g_failures++;
    }
    // Self time: stage excludes inner. Sleeps never return early, and the
    // library's clock reads happen inside the times measured here, so this
    // holds however slow the machine is.
    if (stage_ns < 40 * ms || inner_ns < 20 * ms || inner_ns > inner_wall || stage_ns + inner_ns > wall) {
      std::fprintf(stderr, "FAIL times: stage self %llu ns, inner %llu ns (measured: %llu total, %llu inner)\n",
                   stage_ns, inner_ns, wall, inner_wall);
      g_failures++;
    }

    // Out of order: B (another domain) ends while C, pushed inside it, is
    // still open. Real self times: A 20 ms, B 10 ms, C 20 ms; none counted twice.
    nvtxDomainHandle_t dom = nvtxDomainCreateA("other");
    nvtxEventAttributes_t b{};
    b.version = NVTX_VERSION;
    b.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    b.messageType = NVTX_MESSAGE_TYPE_ASCII;
    b.message.ascii = "B";
    const auto t0 = clock::now();
    nvtxRangePushA("A");
    sleep_ms(10);
    nvtxDomainRangePushEx(dom, &b);
    sleep_ms(10);
    nvtxRangePushA("C");
    sleep_ms(10);
    nvtxDomainRangePop(dom);
    sleep_ms(10);
    nvtxRangePop();  // C
    sleep_ms(10);
    nvtxRangePop();  // A
    const unsigned long long ooo_wall = ns_since(t0);
    times(buf, sizeof buf);
    unsigned long long a = 0, bb = 0, c = 0;
    for (char *line = std::strtok(buf, "\n"); line; line = std::strtok(nullptr, "\n")) {
      char path[256];
      unsigned long long r, ns;
      if (std::sscanf(line, "%255[^\t]\t%llu\t%llu", path, &r, &ns) != 3) continue;
      if (std::strcmp(path, "outer > A") == 0) a = ns;
      if (std::strcmp(path, "outer > A > B") == 0) bb = ns;
      if (std::strcmp(path, "outer > A > C") == 0) c = ns;
    }
    if (a < 20 * ms || bb < 10 * ms || c < 20 * ms || a + bb + c > ooo_wall) {
      std::fprintf(stderr, "FAIL out-of-order times: A %llu, B %llu, C %llu ns (measured total %llu)\n", a, bb, c,
                   ooo_wall);
      g_failures++;
    }

    // Per span: ranges that end while a span is current are also kept for
    // that span, aggregated per path, and moved out when the span changes.
    auto set_span = reinterpret_cast<void (*)(const uint8_t *, const uint8_t *)>(dlsym(h, "warpspan_set_span"));
    auto span_pending = reinterpret_cast<int (*)(char *, size_t)>(dlsym(h, "warpspan_span_nvtx_pending"));
    if (!set_span || !span_pending) {
      std::fprintf(stderr, "FAIL: warpspan_set_span / warpspan_span_nvtx_pending not found\n");
      return 1;
    }
    const uint8_t tid[16] = {1}, sid[8] = {0, 0, 0, 0, 0, 0, 0, 7};
    set_span(tid, sid);
    for (int i = 0; i < 3; i++) {
      nvtxRangePushA("gather batch");
      sleep_ms(1);
      nvtxRangePop();
    }
    nvtxRangePushA("no span later");  // ends after the span is cleared: not per span
    if (span_pending(nullptr, 0) != 0) {
      std::fprintf(stderr, "FAIL span ranges: moved out before the span changed\n");
      g_failures++;
    }
    set_span(nullptr, nullptr);
    nvtxRangePop();
    char sbuf[512];
    const int sn = span_pending(sbuf, sizeof sbuf);
    unsigned long long sr = 0, sns = 0;
    if (sn != 1 || std::sscanf(sbuf, "0000000000000007 outer > gather batch\t%llu\t%llu", &sr, &sns) != 2 || sr != 3 ||
        sns < 3 * ms) {
      std::fprintf(stderr, "FAIL span ranges: %d pending: %s\n", sn, sbuf);
      g_failures++;
    }

    // A child span's stage inside the parent span's stage: the parent's stage
    // leaves it out, so adding the child's rows to the parent counts it once.
    const uint8_t pid_[8] = {0, 0, 0, 0, 0, 0, 0, 8}, cid[8] = {0, 0, 0, 0, 0, 0, 0, 9};
    set_span(tid, pid_);
    nvtxRangePushA("P stage");
    sleep_ms(5);
    set_span(tid, cid);
    nvtxRangePushA("C stage");
    sleep_ms(30);
    nvtxRangePop();
    set_span(tid, pid_);
    sleep_ms(5);
    nvtxRangePop();
    set_span(nullptr, nullptr);
    span_pending(sbuf, sizeof sbuf);
    unsigned long long p_ns = 0, c_ns = 0;
    for (char *line = std::strtok(sbuf, "\n"); line; line = std::strtok(nullptr, "\n")) {
      unsigned long long r, ns;
      if (std::sscanf(line, "0000000000000008 outer > P stage\t%llu\t%llu", &r, &ns) == 2) p_ns = ns;
      if (std::sscanf(line, "0000000000000009 outer > P stage > C stage\t%llu\t%llu", &r, &ns) == 2) c_ns = ns;
    }
    // Parent: 10 ms of its own; counted with the child's 30 ms it would be 40.
    if (c_ns < 30 * ms || p_ns < 10 * ms || p_ns >= c_ns) {
      std::fprintf(stderr, "FAIL nested span stages: parent %llu ns (want ~10 ms, child left out), child %llu ns\n",
                   p_ns, c_ns);
      g_failures++;
    }
    std::printf(g_failures ? "nvtx times test FAILED\n" : "nvtx times test ok\n");
    return g_failures ? 1 : 0;
  }

  expect("push A", "outer", 1);

  // A second module (its own NVTX state) initialises NVTX again on first use.
  void *mod = dlopen(std::getenv("NVTX_TEST_MODULE"), RTLD_NOW);
  auto mpush = mod ? reinterpret_cast<void (*)(const char *)>(dlsym(mod, "module_push")) : nullptr;
  auto mpop = mod ? reinterpret_cast<void (*)()>(dlsym(mod, "module_pop")) : nullptr;
  if (!mpush || !mpop) {
    std::fprintf(stderr, "FAIL: cannot load NVTX_TEST_MODULE (%s)\n", dlerror());
    return 1;
  }
  mpush("from module");
  expect("second module", "outer > from module", 2);
  nvtxRangePushA("main again");
  expect("main inside module range", "outer > from module > main again", 3);
  nvtxRangePop();
  mpop();
  expect("module popped", "outer", 1);
  push_ex("infer s3 f120");
  expect("push Ex", "outer > infer s3 f120", 2);
  if (nvtxRangePop() != 1) std::fprintf(stderr, "FAIL pop level\n"), g_failures++;
  expect("pop", "outer", 1);

  // Domains: a range of another domain can be closed out of order.
  nvtxDomainHandle_t d = nvtxDomainCreateA("tensorrt");
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
  attr.message.registered = nvtxDomainRegisterStringA(d, "layer conv1");
  nvtxDomainRangePushEx(d, &attr);
  nvtxRangePushA("inner");
  expect("domain + default", "outer > layer conv1 > inner", 3);
  nvtxDomainRangePop(d);
  expect("domain popped under default", "outer > inner", 2);
  nvtxRangePop();

  // Registered strings are interned: the same text gives the same handle.
  if (nvtxDomainRegisterStringA(d, "layer conv1") != attr.message.registered)
    std::fprintf(stderr, "FAIL registered strings not interned\n"), g_failures++;

  nvtxRangePushW(L"wide");
  expect("wide", "outer > wide", 2);
  nvtxRangePop();

  push_ex("");
  expect("empty message", "outer > (unnamed range)", 2);
  nvtxRangePop();

  // Each thread has its own stack.
  std::thread t([] {
    expect("new thread starts empty", "", 0);
    nvtxRangePushA("worker");
    expect("thread push", "worker", 1);
    nvtxRangePop();
  });
  t.join();
  expect("main unaffected", "outer", 1);

  // Deeper than the library records: extra levels are ignored, pops still match.
  for (int i = 0; i < 40; i++) nvtxRangePushA("deep");
  for (int i = 0; i < 40; i++) nvtxRangePop();
  expect("after deep nesting", "outer", 1);

  if (nvtxRangePop() != 0) std::fprintf(stderr, "FAIL last pop level\n"), g_failures++;
  expect("empty", "", 0);
  if (nvtxRangePop() != -1) std::fprintf(stderr, "FAIL pop on empty stack\n"), g_failures++;

  std::printf(g_failures ? "nvtx test FAILED (%d)\n" : "nvtx test ok\n", g_failures);
  return g_failures ? 1 : 0;
}
