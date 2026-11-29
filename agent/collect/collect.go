// Package collect aggregates kernel records from all connected processes
// between exports.
package collect

import (
	"math"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/RazinAI/warpspan/agent/wire"
)

// The per-process cap on distinct (kernel, device, span, NVTX labels) samples
// per interval (DefaultMaxKeysPerProcess, or SetMaxSamples). Beyond it, new
// samples are counted without their span and NVTX labels, under the bare kernel
// name, which may use 10% more keys; after that, under OtherKernels. Spans x
// TensorRT layers x kernels reach tens of thousands per second.
const (
	DefaultMaxKeysPerProcess = 100_000
	OtherKernels             = "[other kernels]"
	// OtherNvtx collects NVTX range times past the same cap. The capture
	// library already bounds label paths, so it shouldn't be needed.
	OtherNvtx = "[other NVTX ranges]"
)

// Attr is one resource attribute.
type Attr struct {
	Key, Value string
}

// Process is one injected process (one connection from libwarpspan.so).
type Process struct {
	PID      uint32
	Resource []Attr // OTel resource attributes, service.name first
}

// NvtxDevice in Key.Device marks a span's NVTX range time (CPU thread time,
// Name empty) rather than a kernel. Such samples only go to the per-span view.
const NvtxDevice = ^uint32(0)

// Key groups kernel executions into one profile sample. TraceID/SpanID are
// zero for kernels not launched inside a span.
type Key struct {
	Name    string
	Device  uint32
	TraceID [16]byte
	SpanID  [8]byte
	// Labels holds the NVTX ranges open at launch, outermost first, joined
	// with LabelSep ("" when there were none). A string keeps Key comparable.
	Labels string
}

// LabelSep separates NVTX labels in Key.Labels. NVTX messages are C strings,
// so they can't contain it.
const LabelSep = wire.LabelSep

// LabelList returns the NVTX labels of the key, outermost first.
func (k Key) LabelList() []string {
	if k.Labels == "" {
		return nil
	}
	return strings.Split(k.Labels, LabelSep)
}

// IsNvtx reports whether the sample is NVTX range time of a span.
func (k Key) IsNvtx() bool { return k.Device == NvtxDevice }

// Linked reports whether the sample belongs to a span.
func (k Key) Linked() bool { return k.SpanID != [8]byte{} }

// Stat is the aggregate for one Key.
type Stat struct {
	Count   int64
	TotalNs int64
	// LastEndNs is the latest GPU end time among the merged kernels (CUPTI
	// clock), used to tell whether a span may still get kernels.
	LastEndNs uint64
}

// Merge adds o to s.
func (s Stat) Merge(o Stat) Stat {
	s.Count += o.Count
	s.TotalNs += o.TotalNs
	s.LastEndNs = max(s.LastEndNs, o.LastEndNs)
	return s
}

// ProcessSnapshot is what one process contributed during one interval.
type ProcessSnapshot struct {
	Process *Process
	Samples map[Key]Stat
	// SpanSamples is the per-span view, filled by agent/group from the
	// span-linked Samples; the Collector leaves it empty.
	SpanSamples map[Key]Stat
	// NvtxSamples is the time spent inside NVTX ranges (on CPU threads,
	// whatever they did): Key.Labels is the path, the other fields are zero;
	// Stat.Count is ranges ended, Stat.TotalNs their self time.
	NvtxSamples map[Key]Stat
	// SpanParents maps span -> parent span for the links the bridges
	// reported during the interval (agent/group keeps them longer).
	SpanParents map[[8]byte][8]byte
	// Closed is set on the last snapshot of a process that disconnected.
	Closed   bool
	Dropped  uint64 // records the capture library lost during the interval
	Unlinked int64  // kernels whose span was discarded because of the sample cap
	// StagesDropped: per-span NVTX stage rows dropped at their own cap.
	StagesDropped int64
}

// Snapshot is everything collected during one interval.
type Snapshot struct {
	Start, End time.Time
	Processes  []ProcessSnapshot
}

type procState struct {
	snap         ProcessSnapshot
	stageKeys    int    // NvtxDevice keys in snap.Samples: not counted against the kernel cap
	droppedTotal uint64 // last DroppedTotal reported
	droppedBase  uint64 // DroppedTotal at the start of the interval
	seenDropped  bool
	closed       bool
}

// Collector is safe for concurrent use.
type Collector struct {
	mu    sync.Mutex
	procs map[uint64]*procState
	start time.Time
	extra []Attr // added to every process resource (e.g. k8s.node.name)

	maxKeys, maxKeysHard int
}

// New returns a Collector. extra attributes are added to every resource.
func New(extra []Attr) *Collector {
	c := &Collector{procs: map[uint64]*procState{}, start: time.Now(), extra: extra}
	c.SetMaxSamples(DefaultMaxKeysPerProcess)
	return c
}

// SetMaxSamples sets the per-process cap on distinct samples per interval.
// Call it before connections are added.
func (c *Collector) SetMaxSamples(n int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.maxKeys = max(n, 1)
	c.maxKeysHard = c.maxKeys + max(c.maxKeys/10, 1)
}

// Hello registers the process behind connection id.
func (c *Collector) Hello(id uint64, h *wire.Hello) *Process {
	p := &Process{PID: h.PID, Resource: Resource(h, c.extra)}
	c.mu.Lock()
	c.procs[id] = &procState{snap: ProcessSnapshot{Process: p, Samples: map[Key]Stat{}}}
	c.mu.Unlock()
	return p
}

// Add records a batch of kernels for a connection registered with Hello.
func (c *Collector) Add(id uint64, k *wire.Kernels) {
	c.mu.Lock()
	defer c.mu.Unlock()
	ps := c.procs[id]
	if ps == nil {
		return
	}
	for i := range k.Records {
		r := &k.Records[i]
		dev := r.Device
		if dev == NvtxDevice { // reserved for NVTX stages
			dev--
		}
		key := Key{Name: r.Name, Device: dev, TraceID: r.TraceID, SpanID: r.SpanID, Labels: r.LabelKey}
		kernelKeys := len(ps.snap.Samples) - ps.stageKeys
		st, ok := ps.snap.Samples[key]
		if !ok && kernelKeys >= c.maxKeys && (key.Linked() || key.Labels != "") {
			// Past the soft cap, new samples lose their span and NVTX labels;
			// the reserve up to maxKeysHard keeps bare kernel names.
			if key.Linked() {
				ps.snap.Unlinked++
			}
			key = Key{Name: r.Name, Device: dev}
			st, ok = ps.snap.Samples[key]
		}
		if !ok && kernelKeys >= c.maxKeysHard {
			key = Key{Name: OtherKernels, Device: dev}
			st = ps.snap.Samples[key]
		}
		st.Count++
		if r.EndNs > r.StartNs {
			st.TotalNs += int64(r.EndNs - r.StartNs)
		}
		st.LastEndNs = max(st.LastEndNs, r.EndNs)
		ps.snap.Samples[key] = st
	}
	// DroppedTotal is a lifetime counter; the first value seen (e.g. after an
	// agent restart) is the baseline, not drops of this interval.
	if !ps.seenDropped {
		ps.seenDropped = true
		ps.droppedBase = k.DroppedTotal
	}
	if k.DroppedTotal > ps.droppedTotal {
		ps.droppedTotal = k.DroppedTotal
	}
}

// AddNvtx records NVTX range times for a connection registered with Hello.
func (c *Collector) AddNvtx(id uint64, t *wire.NvtxTimes) {
	c.mu.Lock()
	defer c.mu.Unlock()
	ps := c.procs[id]
	if ps == nil {
		return
	}
	if ps.snap.NvtxSamples == nil {
		ps.snap.NvtxSamples = map[Key]Stat{}
	}
	for _, r := range t.Ranges {
		key := Key{Labels: r.LabelKey}
		st, ok := ps.snap.NvtxSamples[key]
		if !ok && len(ps.snap.NvtxSamples) >= c.maxKeys {
			key = Key{Labels: OtherNvtx}
			st = ps.snap.NvtxSamples[key]
		}
		st.Count = addSat(st.Count, r.Ranges)
		st.TotalNs = addSat(st.TotalNs, r.SelfNs)
		ps.snap.NvtxSamples[key] = st
	}
}

// AddSpanNvtx records per-span NVTX stage times as span-linked samples with
// Device NvtxDevice. They have their own budget (a quarter of the sample
// cap), so they don't push kernels past theirs; past it new ones are dropped
// and counted in StagesDropped.
func (c *Collector) AddSpanNvtx(id uint64, t *wire.SpanNvtxTimes) {
	c.mu.Lock()
	defer c.mu.Unlock()
	ps := c.procs[id]
	if ps == nil {
		return
	}
	for _, r := range t.Ranges {
		if r.SpanID == [8]byte{} {
			continue
		}
		key := Key{Device: NvtxDevice, TraceID: r.TraceID, SpanID: r.SpanID, Labels: r.LabelKey}
		st, ok := ps.snap.Samples[key]
		if !ok {
			if ps.stageKeys >= max(c.maxKeys/4, 1) {
				ps.snap.StagesDropped++
				continue
			}
			ps.stageKeys++
		}
		st.Count = addSat(st.Count, r.Ranges)
		st.TotalNs = addSat(st.TotalNs, r.SelfNs)
		ps.snap.Samples[key] = st
	}
}

// MaxSpanParentsPerInterval bounds the links kept per process per interval.
const MaxSpanParentsPerInterval = 200_000

// AddSpanParents records span -> parent links for a connection.
func (c *Collector) AddSpanParents(id uint64, p *wire.SpanParents) {
	c.mu.Lock()
	defer c.mu.Unlock()
	ps := c.procs[id]
	if ps == nil {
		return
	}
	if ps.snap.SpanParents == nil {
		ps.snap.SpanParents = map[[8]byte][8]byte{}
	}
	for _, l := range p.Links {
		if _, ok := ps.snap.SpanParents[l.SpanID]; !ok && len(ps.snap.SpanParents) >= MaxSpanParentsPerInterval {
			continue
		}
		if l.SpanID != l.ParentID && l.SpanID != [8]byte{} && l.ParentID != [8]byte{} {
			ps.snap.SpanParents[l.SpanID] = l.ParentID
		}
	}
}

// addSat adds a peer-supplied counter without wrapping past math.MaxInt64.
func addSat(a int64, b uint64) int64 {
	if b > uint64(math.MaxInt64-a) {
		return math.MaxInt64
	}
	return a + int64(b)
}

// Close marks a connection as gone; it is removed after the next Snapshot.
func (c *Collector) Close(id uint64) {
	c.mu.Lock()
	if ps := c.procs[id]; ps != nil {
		ps.closed = true
	}
	c.mu.Unlock()
}

// Snapshot returns the data collected since the previous call and resets it.
func (c *Collector) Snapshot(now time.Time) *Snapshot {
	c.mu.Lock()
	defer c.mu.Unlock()
	s := &Snapshot{Start: c.start, End: now}
	ids := make([]uint64, 0, len(c.procs))
	for id := range c.procs {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	for _, id := range ids {
		ps := c.procs[id]
		if ps.droppedTotal > ps.droppedBase {
			ps.snap.Dropped = ps.droppedTotal - ps.droppedBase
		}
		ps.snap.Closed = ps.closed
		if len(ps.snap.Samples) > 0 || len(ps.snap.NvtxSamples) > 0 || len(ps.snap.SpanParents) > 0 ||
			ps.snap.Dropped > 0 || ps.closed {
			s.Processes = append(s.Processes, ps.snap)
		}
		ps.snap = ProcessSnapshot{Process: ps.snap.Process, Samples: map[Key]Stat{}}
		ps.stageKeys = 0
		ps.droppedBase = max(ps.droppedBase, ps.droppedTotal)
		if ps.closed {
			delete(c.procs, id)
		}
	}
	c.start = now
	return s
}

// Resource builds OTel resource attributes for a process from its Hello.
//
// service.name follows the OTel SDK rules, so profiles land under the same
// service as the app's traces: OTEL_SERVICE_NAME, then service.name in
// OTEL_RESOURCE_ATTRIBUTES, then "unknown_service:<executable>".
func Resource(h *wire.Hello, extra []Attr) []Attr {
	hello := map[string]string{}
	for _, kv := range h.Attrs {
		hello[kv.Key] = kv.Value
	}

	attrs := map[string]string{}
	for _, a := range extra {
		attrs[a.Key] = a.Value
	}
	attrs["process.pid"] = strconv.FormatUint(uint64(h.PID), 10)
	for _, k := range []string{"process.executable.name", "host.name"} {
		if v := hello[k]; v != "" {
			attrs[k] = v
		}
	}
	for k, v := range ParseResourceAttributes(hello["env.OTEL_RESOURCE_ATTRIBUTES"]) {
		attrs[k] = v
	}
	if v := hello["env.OTEL_SERVICE_NAME"]; v != "" {
		attrs["service.name"] = v
	}
	if attrs["service.name"] == "" {
		attrs["service.name"] = "unknown_service"
		if exe := hello["process.executable.name"]; exe != "" {
			attrs["service.name"] += ":" + exe
		}
	}

	out := []Attr{{Key: "service.name", Value: attrs["service.name"]}}
	delete(attrs, "service.name")
	keys := make([]string, 0, len(attrs))
	for k := range attrs {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		out = append(out, Attr{Key: k, Value: attrs[k]})
	}
	return out
}

// ParseResourceAttributes parses OTEL_RESOURCE_ATTRIBUTES ("k1=v1,k2=v2",
// values percent-encoded). Malformed entries are skipped.
func ParseResourceAttributes(s string) map[string]string {
	out := map[string]string{}
	for _, part := range strings.Split(s, ",") {
		k, v, ok := strings.Cut(part, "=")
		k = strings.TrimSpace(k)
		if !ok || k == "" {
			continue
		}
		if dv, err := url.PathUnescape(strings.TrimSpace(v)); err == nil {
			out[k] = dv
		}
	}
	return out
}
