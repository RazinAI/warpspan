package timeline

import (
	"bytes"
	"compress/gzip"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/protobuf/encoding/protowire"

	"github.com/RazinAI/warpspan/agent/collect"
	"github.com/RazinAI/warpspan/agent/wire"
)

func sid(b byte) [8]byte    { return [8]byte{b} }
func tid16(b byte) [16]byte { return [16]byte{b} }

// Argus-like: a batch span, its child spans, then back to no span.
func TestRequestIntervals(t *testing.T) {
	sw := []switchEv{
		{tid: 1, ts: 100, trace: tid16(1), span: sid(1)}, // infer batch (request)
		{tid: 1, ts: 110, trace: tid16(1), span: sid(2)}, // gather batch (child)
		{tid: 1, ts: 120, trace: tid16(1), span: sid(1)},
		{tid: 1, ts: 130, trace: tid16(1), span: sid(3)}, // tensorrt infer: a long child
		{tid: 1, ts: 9000, trace: tid16(1), span: sid(1)},
		{tid: 1, ts: 9010}, // no span: the request ends
		{tid: 2, ts: 200, trace: tid16(9), span: sid(9)}, // another request, still running
	}
	got := requestIntervals(sw)
	if len(got) != 2 {
		t.Fatalf("want two requests, got %+v", got)
	}
	for _, q := range got {
		switch q.trace {
		case tid16(1):
			if q.span != sid(1) || q.start != 100 || q.end != 9010 || !q.ended {
				t.Errorf("request 1 %+v: a long child span must not end it", q)
			}
		case tid16(9):
			if q.ended {
				t.Errorf("request 9 is still running: %+v", q)
			}
		}
	}
}

// asyncio: one thread switches between two requests.
func TestRequestIntervalsInterleaved(t *testing.T) {
	sw := []switchEv{
		{tid: 1, ts: 0, trace: tid16(1), span: sid(1)},
		{tid: 1, ts: 10, trace: tid16(2), span: sid(2)},
		{tid: 1, ts: 20, trace: tid16(1), span: sid(1)},
		{tid: 1, ts: 30},
		{tid: 1, ts: 40, trace: tid16(2), span: sid(2)},
		{tid: 1, ts: 50},
	}
	by := map[[16]byte]requestInterval{}
	for _, q := range requestIntervals(sw) {
		by[q.trace] = q
	}
	if q := by[tid16(1)]; q.start != 0 || q.end != 30 || !q.ended {
		t.Errorf("request 1 %+v", q)
	}
	if q := by[tid16(2)]; q.start != 10 || q.end != 50 || !q.ended {
		t.Errorf("request 2 %+v", q)
	}
}

// A buffer full of span switches (no kernels or ranges) must not crash.
func TestCapSwitchesOnly(t *testing.T) {
	o := DefaultOptions()
	o.MaxEvents = 2000
	r := New(o, &Store{Dir: t.TempDir()})
	r.Hello(1, &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "s"}}})
	ev := make([]wire.TimelineEvent, 5000)
	for i := range ev {
		ev[i] = wire.TimelineEvent{TID: 1, Kind: wire.EventSpan, StartNs: uint64(i), TraceID: tid16(1), SpanID: sid(byte(i%7 + 1))}
	}
	r.AddTimeline(1, &wire.Timeline{MonoNs: 5000, Events: ev})
	if n := len(r.procs[1].switches); n > 2000 {
		t.Fatalf("%d switches kept past the cap", n)
	}
}

func TestLanes(t *testing.T) {
	// Two overlapping, one after both: two lanes.
	got := lanes([]uint64{0, 5, 20}, []uint64{10, 15, 30})
	if got[0] == got[1] || got[2] != got[0] {
		t.Fatalf("lanes %v", got)
	}
}

// decodedTrace is the subset of a Perfetto trace the tests look at.
type decodedTrace struct {
	tracks         map[uint64]string // uuid -> name
	parent         map[uint64]uint64
	begins, ends   int
	names          map[uint64]string // interned event names
	beginNames     []string
	flows, endFlow int
}

func decode(t *testing.T, b []byte) decodedTrace {
	d := decodedTrace{tracks: map[uint64]string{}, parent: map[uint64]uint64{}, names: map[uint64]string{}}
	fields := func(b []byte, fn func(num protowire.Number, typ protowire.Type, v []byte, n uint64)) {
		for len(b) > 0 {
			num, typ, l := protowire.ConsumeTag(b)
			if l < 0 {
				t.Fatal("bad tag")
			}
			b = b[l:]
			switch typ {
			case protowire.VarintType:
				v, l := protowire.ConsumeVarint(b)
				fn(num, typ, nil, v)
				b = b[l:]
			case protowire.Fixed64Type:
				v, l := protowire.ConsumeFixed64(b)
				fn(num, typ, nil, v)
				b = b[l:]
			case protowire.BytesType:
				v, l := protowire.ConsumeBytes(b)
				fn(num, typ, v, 0)
				b = b[l:]
			default:
				t.Fatalf("unexpected wire type %v", typ)
			}
		}
	}
	fields(b, func(_ protowire.Number, _ protowire.Type, pkt []byte, _ uint64) {
		fields(pkt, func(num protowire.Number, _ protowire.Type, v []byte, _ uint64) {
			switch num {
			case fPacketTrackDescr:
				var uuid, parent uint64
				var name string
				fields(v, func(n protowire.Number, _ protowire.Type, s []byte, x uint64) {
					switch n {
					case fTrackUUID:
						uuid = x
					case fTrackParentUUID:
						parent = x
					case fTrackName:
						name = string(s)
					}
				})
				d.tracks[uuid], d.parent[uuid] = name, parent
			case fPacketInterned:
				fields(v, func(_ protowire.Number, _ protowire.Type, en []byte, _ uint64) {
					var iid uint64
					var name string
					fields(en, func(n protowire.Number, _ protowire.Type, s []byte, x uint64) {
						if n == fEventNameIIDTag {
							iid = x
						} else if n == fEventNameName {
							name = string(s)
						}
					})
					d.names[iid] = name
				})
			case fPacketTrackEvent:
				var typ, iid uint64
				fields(v, func(n protowire.Number, _ protowire.Type, _ []byte, x uint64) {
					switch n {
					case fEventType:
						typ = x
					case fEventNameIID:
						iid = x
					case fEventFlowIDs:
						d.flows++
					case fEventTermFlows:
						d.endFlow++
					}
				})
				if typ == typeSliceBegin {
					d.begins++
					d.beginNames = append(d.beginNames, d.names[iid])
				} else {
					d.ends++
				}
			}
		})
	})
	return d
}

func testWindow() (eventsCopy, window, *collect.Process) {
	const offset = 1_000_000 // GPU clock = monotonic + offset
	labels := "infer batch n=8" + collect.LabelSep + "/model/model.0/conv"
	c := eventsCopy{
		ranges: []rangeEv{
			{tid: 7, labels: "infer batch n=8", start: 100, end: 900, span: sid(3)},
			{tid: 7, labels: labels, start: 150, end: 200, span: sid(3)},
			{tid: 8, labels: "decode s1 f#", start: 120, end: 400},
			{tid: 9, labels: "decode s1 f#", start: 130, end: 380}, // overlaps: second lane
		},
		kernels: []kernelEv{{name: "sm80_xmma_fprop_implicit_gemm_f16", start: 300 + offset, end: 350 + offset,
			device: 0, ctx: 1, str: 13, labels: labels, launchTID: 7, launchMono: 160, span: sid(3)}},
		switches: []switchEv{{tid: 7, ts: 90, trace: tid16(1), span: sid(1)}, {tid: 7, ts: 95, trace: tid16(1), span: sid(3)},
			{tid: 7, ts: 910}},
	}
	p := &collect.Process{PID: 42, Resource: []collect.Attr{{Key: "service.name", Value: "argus"}}}
	return c, window{start: 0, end: 1000, offset: offset, reason: "periodic"}, p
}

func TestBuildTrace(t *testing.T) {
	c, w, p := testWindow()
	d := decode(t, c.build(p, w))
	if d.begins != d.ends {
		t.Fatalf("%d begins, %d ends", d.begins, d.ends)
	}
	want := map[string]bool{"argus (pid 42)": false, "NVTX ranges": false, "infer batch n=8": false,
		"/model/model.0/conv": false, "decode s1 f#": false, "GPU": false, "cuda:0": false,
		"stream 13 (context 1)": false, "Requests": false, "Threads": false}
	nested := false
	for u, name := range d.tracks {
		if _, ok := want[name]; ok {
			want[name] = true
		}
		if name == "/model/model.0/conv" && d.tracks[d.parent[u]] == "infer batch n=8" {
			nested = true
		}
	}
	for name, seen := range want {
		if !seen {
			t.Errorf("no track %q (have %v)", name, d.tracks)
		}
	}
	if !nested {
		t.Error("a nested label's row must sit under its parent label's row")
	}
	// Slices: 4 label occurrences, the kernel twice (under its label, on its
	// stream), the 4 ranges again on thread rows, 1 request.
	if d.begins != 4+2+4+1 {
		t.Errorf("%d slices: %v", d.begins, d.beginNames)
	}
	if d.flows != 1 || d.endFlow != 1 {
		t.Errorf("flows: %d starts, %d ends; want the kernel linked to the range it was launched in", d.flows, d.endFlow)
	}
	found := false
	for _, n := range d.beginNames {
		if n == "convolution: sm80_xmma_fprop_implicit_gemm_f16" {
			found = true
		}
	}
	if !found {
		t.Errorf("kernel slice should be named with its kind: %v", d.beginNames)
	}
}

func TestStore(t *testing.T) {
	dir := t.TempDir()
	s := &Store{Dir: dir, MaxBytes: 1 << 20}
	c, w, p := testWindow()
	if err := s.Write(p, w, c.build(p, w)); err != nil {
		t.Fatal(err)
	}
	all, err := s.List("argus", time.Unix(0, 0), time.Now().Add(time.Hour))
	if err != nil || len(all) != 1 {
		t.Fatalf("list: %v %v", all, err)
	}
	path := s.Path(all[0].File)
	if path == "" {
		t.Fatalf("Path rejected %q", all[0].File)
	}
	f, _ := os.Open(path)
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := io.ReadAll(zr)
	if got, want := decode(t, raw), decode(t, c.build(p, w)); got.begins != want.begins || len(got.tracks) != len(want.tracks) {
		t.Errorf("stored trace has %d slices and %d tracks, want %d and %d", got.begins, len(got.tracks), want.begins, len(want.tracks))
	}
	for _, bad := range []string{"../x.pftrace.gz", "a/b.pftrace.gz", "x.json", "x y.pftrace.gz"} {
		if s.Path(bad) != "" {
			t.Errorf("Path accepted %q", bad)
		}
	}
	// Past MaxBytes the oldest go.
	s.MaxBytes = 1
	w.start, w.end = 2000, 3000
	if err := s.Write(p, w, c.build(p, w)); err != nil {
		t.Fatal(err)
	}
	left, _ := filepath.Glob(filepath.Join(dir, "*.pftrace.gz"))
	if len(left) > 1 {
		t.Errorf("%d windows left past MaxBytes", len(left))
	}
}

// Windows are cut once kernels have had time to arrive (Lag), periodically
// and around the slowest request.
func TestRecorderWindows(t *testing.T) {
	dir := t.TempDir()
	opts := DefaultOptions()
	opts.Every, opts.Lag, opts.Window = 5*time.Second, time.Second, 100*time.Millisecond
	r := New(opts, &Store{Dir: dir})
	p := &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "svc"}}}
	r.Hello(1, p)
	ms := uint64(time.Millisecond)
	// A 300 ms request at 1 s, a 50 ms one at 2 s; the clock is at 4 s.
	r.AddTimeline(1, &wire.Timeline{MonoNs: 4000 * ms, GPUClockNs: 4000 * ms, Events: []wire.TimelineEvent{
		{TID: 1, Kind: wire.EventSpan, StartNs: 1000 * ms, TraceID: tid16(1), SpanID: sid(1)},
		{TID: 1, Kind: wire.EventRange, Labels: []string{"work"}, LabelKey: "work", StartNs: 1000 * ms, EndNs: 1300 * ms, SpanID: sid(1)},
		{TID: 1, Kind: wire.EventSpan, StartNs: 1300 * ms},
		{TID: 1, Kind: wire.EventSpan, StartNs: 2000 * ms, TraceID: tid16(2), SpanID: sid(2)},
		{TID: 1, Kind: wire.EventSpan, StartNs: 2050 * ms},
	}})
	if errs := r.Tick(); len(errs) > 0 {
		t.Fatal(errs)
	}
	// Later: the trigger period (5 s) and the first periodic window are due.
	r.AddTimeline(1, &wire.Timeline{MonoNs: 12000 * ms, GPUClockNs: 12000 * ms, Events: []wire.TimelineEvent{
		{TID: 1, Kind: wire.EventRange, Labels: []string{"work"}, LabelKey: "work", StartNs: 10950 * ms, EndNs: 10980 * ms},
	}})
	if errs := r.Tick(); len(errs) > 0 {
		t.Fatal(errs)
	}
	list, _ := r.store.List("svc", time.Unix(0, 0), time.Now().Add(time.Hour))
	reasons := map[string]WindowInfo{}
	for _, w := range list {
		reasons[w.Reason] = w
	}
	if _, ok := reasons["periodic"]; !ok {
		t.Errorf("no periodic window: %+v", list)
	}
	slow, ok := reasons["slowest"]
	if !ok || slow.SpanID != "0100000000000000" {
		t.Fatalf("slowest window should be the 300 ms request (the slowest of the period): %+v", list)
	}
	if len(list) != 2 {
		t.Errorf("want one periodic and one slowest window, got %+v", list)
	}
	if d := slow.End.Sub(slow.Start); d < 300*time.Millisecond || d > 400*time.Millisecond {
		t.Errorf("slowest window is %v long", d)
	}
}

// An agent uploads to a gateway; reads need the read token, the viewer page doesn't.
func TestGatewayUploadAndTokens(t *testing.T) {
	gwStore := &Store{Dir: t.TempDir()}
	ui := t.TempDir()
	os.WriteFile(filepath.Join(ui, "index.html"), []byte("<html></html>"), 0o644)
	gw := httptest.NewServer(Handler(gwStore, ui, HandlerOptions{Uploads: true, UploadToken: "up", ReadToken: "rd"}))
	defer gw.Close()

	// The agent writes a window locally and pushes it.
	agentStore := &Store{Dir: t.TempDir(), Node: "gpu-node-1"}
	pusher := NewPusher(agentStore, gw.URL, "up", slog.New(slog.NewTextHandler(io.Discard, nil)))
	defer pusher.Close(time.Second)
	agentStore.OnWrite = pusher.Push
	c, w, p := testWindow()
	w.offset = time.Now().UnixNano() // the gateway refuses windows dated far from now
	if err := agentStore.Write(p, w, c.build(p, w)); err != nil {
		t.Fatal(err)
	}
	var list []WindowInfo
	for i := 0; i < 100 && len(list) == 0; i++ {
		time.Sleep(20 * time.Millisecond)
		list, _ = gwStore.List("", time.Unix(0, 0), time.Now().Add(time.Hour))
	}
	if len(list) != 1 || list[0].Node != "gpu-node-1" || !strings.HasPrefix(list[0].File, "gpu-node-1-") {
		t.Fatalf("gateway has %+v", list)
	}

	get := func(path, token string) int {
		req, _ := http.NewRequest(http.MethodGet, gw.URL+path, nil)
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	if got := get("/api/windows", ""); got != http.StatusUnauthorized {
		t.Errorf("list without read token: %d", got)
	}
	if got := get("/api/windows", "rd"); got != http.StatusOK {
		t.Errorf("list with read token: %d", got)
	}
	if got := get("/files/"+list[0].File, "rd"); got != http.StatusOK {
		t.Errorf("fetch with read token: %d", got)
	}
	if got := get("/embed", ""); got != http.StatusOK {
		t.Errorf("viewer page needs no token: %d", got)
	}
	// Uploads need the upload token and a gzipped body.
	post := func(token string, body []byte, meta string) int {
		req, _ := http.NewRequest(http.MethodPost, gw.URL+"/api/windows", bytes.NewReader(body))
		req.Header.Set("X-Warpspan-Window", meta)
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		resp, _ := http.DefaultClient.Do(req)
		resp.Body.Close()
		return resp.StatusCode
	}
	if got := post("", []byte{0x1f, 0x8b}, `{"file":"x.pftrace.gz"}`); got != http.StatusUnauthorized {
		t.Errorf("upload without token: %d", got)
	}
	if got := post("up", []byte("not gzip"), `{"file":"x.pftrace.gz"}`); got != http.StatusBadRequest {
		t.Errorf("upload of a non-gzip body: %d", got)
	}
	if got := post("up", []byte{0x1f, 0x8b}, `{"file":"../x.pftrace.gz"}`); got != http.StatusBadRequest {
		t.Errorf("upload with a bad file name: %d", got)
	}
}

// Windows written while the gateway is down are sent once it is back.
func TestPusherRetries(t *testing.T) {
	var up atomic.Bool
	gwStore := &Store{Dir: t.TempDir()}
	inner := Handler(gwStore, "", HandlerOptions{Uploads: true})
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !up.Load() {
			http.Error(w, "down", http.StatusServiceUnavailable)
			return
		}
		inner.ServeHTTP(w, r)
	}))
	defer gw.Close()
	agentStore := &Store{Dir: t.TempDir(), Node: "n"}
	pusher := NewPusher(agentStore, gw.URL, "", slog.New(slog.NewTextHandler(io.Discard, nil)))
	agentStore.OnWrite = pusher.Push
	c, w, p := testWindow()
	w.offset = time.Now().UnixNano()
	if err := agentStore.Write(p, w, c.build(p, w)); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	up.Store(true)
	pusher.Close(5 * time.Second) // sends what's pending
	if list, _ := gwStore.List("", time.Unix(0, 0), time.Now().Add(time.Hour)); len(list) != 1 {
		t.Fatalf("window not delivered after the gateway came back: %+v", list)
	}
}

func TestWindowValidation(t *testing.T) {
	now := time.Now()
	ok := WindowInfo{File: "n-svc-1-2-periodic.pftrace.gz", Node: "n", Start: now.Add(-time.Minute), End: now}
	if err := ok.validate(now); err != nil {
		t.Fatal(err)
	}
	for name, w := range map[string]WindowInfo{
		"other node's file": {File: "m-svc.pftrace.gz", Node: "n", Start: ok.Start, End: ok.End},
		"end before start":  {File: ok.File, Node: "n", Start: now, End: now.Add(-time.Second)},
		"far future":        {File: ok.File, Node: "n", Start: now.Add(48 * time.Hour), End: now.Add(49 * time.Hour)},
		"long service":      {File: ok.File, Node: "n", Service: strings.Repeat("s", 300), Start: ok.Start, End: ok.End},
	} {
		if w.validate(now) == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if (&Store{}).Path(".pftrace.gz") != "" {
		t.Error("empty file name accepted")
	}
}

// A library that goes idle (triggered recording) ends its open requests, and
// no window is written for the time nothing was recorded.
func TestRecorderIdle(t *testing.T) {
	ms := uint64(time.Millisecond)
	got := requestIntervals([]switchEv{
		{tid: 1, ts: 1000 * ms, trace: tid16(1), span: sid(1)},
		{ts: 1200 * ms, idle: true},
		{tid: 1, ts: 9000 * ms, trace: tid16(1), span: sid(1)}, // recording again, still in the span
		{tid: 1, ts: 9100 * ms},
	})
	// The same trace in a later recording is a new interval: none spans the
	// time nothing was recorded.
	sort.Slice(got, func(i, j int) bool { return got[i].start < got[j].start })
	if len(got) != 2 || got[0].start != 1000*ms || got[0].end != 1200*ms || got[1].start != 9000*ms || got[1].end != 9100*ms {
		t.Fatalf("intervals: %+v", got)
	}
	got = requestIntervals([]switchEv{
		{tid: 1, ts: 1000 * ms, trace: tid16(1), span: sid(1)},
		{ts: 1200 * ms, idle: true},
		{tid: 2, ts: 9000 * ms, trace: tid16(2), span: sid(2)},
	})
	for _, q := range got {
		if q.trace == tid16(1) && (!q.ended || q.end != 1200*ms) {
			t.Errorf("the request open when recording stopped should end there: %+v", q)
		}
	}

	opts := DefaultOptions()
	opts.Every, opts.Lag, opts.Window, opts.Triggers = 2*time.Second, time.Second, 100*time.Millisecond, false
	r := New(opts, &Store{Dir: t.TempDir()})
	r.Hello(1, &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "svc"}}})
	r.AddTimeline(1, &wire.Timeline{MonoNs: 1000 * ms, GPUClockNs: 1000 * ms, Events: []wire.TimelineEvent{
		{TID: 1, Kind: wire.EventRange, Labels: []string{"work"}, LabelKey: "work", StartNs: 900 * ms, EndNs: 950 * ms},
		{Kind: wire.EventIdle, StartNs: 1000 * ms},
	}})
	for at := uint64(2000); at <= 20000; at += 1000 { // idle: only clock samples
		r.AddTimeline(1, &wire.Timeline{MonoNs: at * ms, GPUClockNs: at * ms})
		if errs := r.Tick(); len(errs) > 0 {
			t.Fatal(errs)
		}
	}
	list, _ := r.store.List("svc", time.Unix(0, 0), time.Now().Add(time.Hour))
	if len(list) != 1 || list[0].End.UnixMilli() != 1000 {
		t.Fatalf("want only the window at the end of the recording, got %+v", list)
	}
	// A 3 s recording of kernels only (no NVTX, no spans), after a long idle
	// time: a window at its start and one at its end.
	kernels := func(from, to uint64) *wire.Kernels {
		k := &wire.Kernels{}
		for at := from; at < to; at += 10 {
			k.Records = append(k.Records, wire.Kernel{Name: "k", StartNs: at * ms, EndNs: (at + 5) * ms})
		}
		return k
	}
	r.AddTimeline(1, &wire.Timeline{MonoNs: 131000 * ms, GPUClockNs: 131000 * ms, Events: []wire.TimelineEvent{
		{Kind: wire.EventRecord, StartNs: 130500 * ms}}})
	for at := uint64(131000); at <= 140000; at += 1000 {
		var ev []wire.TimelineEvent
		if at == 134000 {
			ev = []wire.TimelineEvent{{Kind: wire.EventIdle, StartNs: 133500 * ms}}
		}
		if at <= 134000 {
			r.AddKernels(1, kernels(at-1000, min(at, 133500)))
		}
		r.AddTimeline(1, &wire.Timeline{MonoNs: at * ms, GPUClockNs: at * ms, Events: ev})
		if errs := r.Tick(); len(errs) > 0 {
			t.Fatal(errs)
		}
	}
	list, _ = r.store.List("svc", time.Unix(0, 0), time.Now().Add(time.Hour))
	if len(list) != 3 {
		t.Fatalf("want a window at the start and at the end of the second recording, got %+v", list)
	}
}
