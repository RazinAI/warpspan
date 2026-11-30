// Package timeline keeps a short rolling buffer of every NVTX range, span
// switch and kernel per process, and writes windows of it as Perfetto traces:
// the timeline view of ADR 0004. Windows are taken periodically and around
// the slowest request of each interval.
package timeline

import (
	"encoding/hex"
	"fmt"
	"hash/fnv"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/RazinAI/warpspan/agent/collect"
	"github.com/RazinAI/warpspan/agent/wire"
)

// Options configure a Recorder.
type Options struct {
	Buffer         time.Duration // how much history is kept per process
	MaxEvents      int           // per process; oldest dropped past it
	MaxEventsTotal int           // over all processes (the node); split evenly
	Every          time.Duration // periodic windows; 0: none
	Window         time.Duration // length of a periodic window
	Lag            time.Duration // how long to wait for late kernels before writing
	Triggers       bool          // a window around the slowest request
	TriggerEvery   time.Duration // the slowest request of each such period gets a window
	Margin         time.Duration // added around a triggered request
}

// DefaultOptions are the agent's defaults.
func DefaultOptions() Options {
	return Options{Buffer: 10 * time.Second, MaxEvents: 600_000, MaxEventsTotal: 1_200_000, Every: time.Minute,
		Window: time.Second, Lag: 3 * time.Second, Triggers: true, TriggerEvery: 5 * time.Second,
		Margin: 20 * time.Millisecond}
}

type kernelEv struct {
	name             string
	start, end       uint64 // GPU clock
	device, ctx, str uint32
	labels           string
	launchTID        uint32
	launchMono       uint64
	span             [8]byte
}

type rangeEv struct {
	tid        uint32
	labels     string
	start, end uint64 // monotonic
	span       [8]byte
}

type switchEv struct {
	tid   uint32
	ts    uint64
	trace [16]byte
	span  [8]byte
	idle  bool // not a switch: the library stopped recording at ts
}

type proc struct {
	p          *collect.Process
	kernels    []kernelEv
	ranges     []rangeEv
	switches   []switchEv
	offset     int64 // GPU clock minus monotonic, from the latest clock sample
	haveClock  bool
	first      uint64 // first clock sample (monotonic)
	latest     uint64 // newest monotonic time seen
	oldest     uint64 // events before this were dropped from the buffer
	nextPeriod uint64
	periodDone bool // a periodic window was written
	trigStart  uint64
	cand       requestInterval // slowest request of the current trigger period
	scanned    uint64          // requests ending before this were considered
	dropped    uint64          // library-side drops (timeline events), lifetime
	idleSince  uint64          // the library is idle (not recording) since then; 0: recording
	lastAt     uint64          // a recording ended then and its last window isn't written yet
	recorded   bool            // an event or kernel has arrived
	closed     bool
}

// Recorder is safe for concurrent use.
type Recorder struct {
	opts  Options
	store *Store
	mu    sync.Mutex
	procs map[uint64]*proc
}

// New returns a Recorder writing windows to store.
func New(opts Options, store *Store) *Recorder {
	return &Recorder{opts: opts, store: store, procs: map[uint64]*proc{}}
}

// Hello registers the process behind connection id.
func (r *Recorder) Hello(id uint64, p *collect.Process) {
	r.mu.Lock()
	r.procs[id] = &proc{p: p}
	r.mu.Unlock()
}

// Close marks a connection as gone; its buffer is written out by Tick.
func (r *Recorder) Close(id uint64) {
	r.mu.Lock()
	if pr := r.procs[id]; pr != nil {
		pr.closed = true
	}
	r.mu.Unlock()
}

// AddKernels adds kernels (protocol version 3 fields) to the buffer. Kernels
// that arrive before the process's first clock sample can't be placed and are
// dropped; so are all kernels of a library with the timeline off (it sends no
// clock), which keeps the agent's memory for it at zero.
func (r *Recorder) AddKernels(id uint64, k *wire.Kernels) {
	r.mu.Lock()
	defer r.mu.Unlock()
	pr := r.procs[id]
	if pr == nil || !pr.haveClock {
		return
	}
	for i := range k.Records {
		rec := &k.Records[i]
		pr.kernels = append(pr.kernels, kernelEv{name: rec.Name, start: rec.StartNs, end: rec.EndNs,
			device: rec.Device, ctx: rec.Context, str: rec.Stream, labels: rec.LabelKey,
			launchTID: rec.LaunchTID, launchMono: rec.LaunchNs, span: rec.SpanID})
		pr.recorded = true
	}
	r.cap(pr)
}

// AddTimeline adds ranges and span switches, and the clock sample.
func (r *Recorder) AddTimeline(id uint64, t *wire.Timeline) {
	r.mu.Lock()
	defer r.mu.Unlock()
	pr := r.procs[id]
	if pr == nil {
		return
	}
	if !pr.haveClock {
		pr.first, pr.trigStart, pr.oldest = t.MonoNs, t.MonoNs, t.MonoNs
		// The first periodic window once a whole one has been recorded.
		pr.nextPeriod = t.MonoNs + uint64(r.opts.Window+r.opts.Lag)
	}
	pr.offset, pr.haveClock = int64(t.GPUClockNs)-int64(t.MonoNs), true
	pr.latest = max(pr.latest, t.MonoNs)
	pr.dropped = max(pr.dropped, t.DroppedTotal)
	for i := range t.Events {
		e := &t.Events[i]
		switch e.Kind {
		case wire.EventRange:
			pr.ranges = append(pr.ranges, rangeEv{tid: e.TID, labels: e.LabelKey, start: e.StartNs, end: e.EndNs, span: e.SpanID})
		case wire.EventSpan:
			pr.switches = append(pr.switches, switchEv{tid: e.TID, ts: e.StartNs, trace: e.TraceID, span: e.SpanID})
		case wire.EventIdle:
			pr.switches = append(pr.switches, switchEv{ts: e.StartNs, idle: true})
			if e.StartNs > pr.idleSince {
				pr.idleSince, pr.lastAt = e.StartNs, e.StartNs
			}
			continue
		case wire.EventRecord:
			// A new recording: its first periodic window as for a new process.
			if e.StartNs >= pr.idleSince {
				pr.idleSince = 0
				pr.nextPeriod = e.StartNs + uint64(r.opts.Window+r.opts.Lag)
			}
			continue
		}
		pr.recorded = true
	}
	r.cap(pr)
}

// cap keeps a process within its share of the event budget, dropping the
// oldest tenth of its largest kind of event at a time.
func (r *Recorder) cap(pr *proc) {
	limit := r.opts.MaxEvents
	if r.opts.MaxEventsTotal > 0 {
		limit = min(limit, r.opts.MaxEventsTotal/max(len(r.procs), 1))
	}
	limit = max(limit, 1000)
	for len(pr.kernels)+len(pr.ranges)+len(pr.switches) > limit {
		k, rg, sw := len(pr.kernels), len(pr.ranges), len(pr.switches)
		switch {
		case k >= rg && k >= sw:
			pr.oldest = max(pr.oldest, uint64(int64(pr.kernels[k/10].end)-pr.offset))
			pr.kernels = pr.kernels[k/10+1:]
		case rg >= sw:
			pr.oldest = max(pr.oldest, pr.ranges[rg/10].end)
			pr.ranges = pr.ranges[rg/10+1:]
		default:
			pr.oldest = max(pr.oldest, pr.switches[sw/10].ts)
			pr.switches = pr.switches[sw/10+1:]
		}
	}
}

// Tick writes the windows that are due and trims old events. Call it about
// once a second.
func (r *Recorder) Tick() []error {
	r.mu.Lock()
	type job struct {
		pr     *proc
		w      window
		events eventsCopy
	}
	var jobs []job
	for id, pr := range r.procs {
		if !pr.haveClock {
			if pr.closed {
				delete(r.procs, id)
			}
			continue
		}
		for _, w := range r.due(pr) {
			w.cut = w.start < pr.oldest
			ev := pr.copyRange(w.start, w.end, pr.offset)
			if len(ev.kernels)+len(ev.ranges) == 0 {
				continue // nothing ran, or the library was idle (not recording): no window
			}
			if w.reason == "periodic" {
				pr.periodDone = true
			}
			jobs = append(jobs, job{pr: pr, w: w, events: ev})
		}
		pr.trim(pr.latest - min(pr.latest, uint64(r.opts.Buffer)))
		if pr.closed {
			delete(r.procs, id)
		}
	}
	r.mu.Unlock()
	var errs []error
	for _, j := range jobs {
		if err := r.store.Write(j.pr.p, j.w, j.events.build(j.pr.p, j.w)); err != nil {
			errs = append(errs, err)
		}
	}
	return errs
}

type window struct {
	start, end uint64 // monotonic
	offset     int64
	reason     string
	trace      [16]byte
	span       [8]byte
	cut        bool // starts before the oldest event still buffered
}

// due returns the windows of pr that can be written now.
func (r *Recorder) due(pr *proc) []window {
	var out []window
	lag := uint64(r.opts.Lag)
	ready := pr.latest - min(pr.latest, lag) // kernels up to here have had time to arrive
	if pr.closed {
		ready = pr.latest
	}
	win := uint64(r.opts.Window)
	if r.opts.Every > 0 && pr.lastAt != 0 && ready >= pr.lastAt {
		// The end of a recording, however short it was.
		out = append(out, window{start: pr.lastAt - min(pr.lastAt, win), end: pr.lastAt, offset: pr.offset, reason: "periodic"})
		pr.lastAt = 0
	}
	if r.opts.Every > 0 && ready >= pr.nextPeriod && pr.idleSince != 0 && ready-min(ready, win) >= pr.idleSince {
		pr.nextPeriod = ready + uint64(r.opts.Every) // nothing was recorded in it: no window
	} else if r.opts.Every > 0 && ready >= pr.nextPeriod {
		out = append(out, window{start: ready - min(ready, win), end: ready, offset: pr.offset, reason: "periodic"})
		pr.nextPeriod = ready + uint64(r.opts.Every)
	} else if r.opts.Every > 0 && pr.closed && !pr.periodDone && pr.recorded {
		// A process that ran less than a window: its last second.
		out = append(out, window{start: max(pr.first, pr.latest-min(pr.latest, win)), end: pr.latest, offset: pr.offset,
			reason: "periodic"})
	}
	if r.opts.Triggers {
		// The slowest request that ended in each TriggerEvery period.
		for _, q := range requestIntervals(pr.switches) {
			if q.ended && q.end > pr.scanned && q.end <= ready && q.end-q.start > pr.cand.end-pr.cand.start {
				pr.cand = q
			}
		}
		pr.scanned = max(pr.scanned, ready)
		if (ready >= pr.trigStart+uint64(r.opts.TriggerEvery) || pr.closed) && pr.cand.end != 0 {
			m := uint64(r.opts.Margin)
			c := pr.cand
			out = append(out, window{start: c.start - min(c.start, m), end: c.end + m, offset: pr.offset,
				reason: "slowest", trace: c.trace, span: c.span})
			pr.cand = requestInterval{}
		}
		if ready >= pr.trigStart+uint64(r.opts.TriggerEvery) {
			pr.trigStart = ready
		}
	}
	return out
}

type requestInterval struct {
	trace      [16]byte
	span       [8]byte // the first span of the trace seen (its root, normally)
	start, end uint64
	ended      bool // no thread is in the trace any more
}

// requestIntervals turns span switches into one interval per request, a
// trace: from when a thread first entered one of its spans to when the last
// thread left the trace (switched to no span or to another trace). Switching
// between spans of one trace (a request's child spans) doesn't end it, and a
// thread switching to another trace (asyncio interleaving requests) ends the
// first one only on that thread.
func requestIntervals(sw []switchEv) []requestInterval {
	sorted := append([]switchEv(nil), sw...)
	sort.SliceStable(sorted, func(i, j int) bool { return sorted[i].ts < sorted[j].ts })
	cur := map[uint32][16]byte{} // trace each thread is in
	var out []requestInterval
	all := map[[16]byte]*requestInterval{}
	open := map[[16]byte]int{} // threads in the trace
	for _, s := range sorted {
		if s.idle { // recording stopped: every request is over as far as we know
			for tid, tr := range cur {
				if q := all[tr]; q != nil {
					q.end = max(q.end, s.ts)
					if open[tr]--; open[tr] == 0 {
						q.ended = true
					}
				}
				delete(cur, tid)
			}
			// The same trace seen in a later recording is a new interval, not
			// one that spans the time nothing was recorded.
			for tr, q := range all {
				if q.end > q.start {
					out = append(out, *q)
				}
				delete(all, tr)
				delete(open, tr)
			}
			continue
		}
		if prev, ok := cur[s.tid]; ok && prev != s.trace {
			if q := all[prev]; q != nil {
				q.end = max(q.end, s.ts)
				if open[prev]--; open[prev] == 0 {
					q.ended = true
				}
			}
			delete(cur, s.tid)
		}
		if s.span == [8]byte{} {
			continue
		}
		if _, in := cur[s.tid]; in {
			continue // another span of the same trace on this thread
		}
		cur[s.tid] = s.trace
		q := all[s.trace]
		if q == nil {
			q = &requestInterval{trace: s.trace, span: s.span, start: s.ts}
			all[s.trace] = q
		}
		q.ended = false
		open[s.trace]++
	}
	var last uint64
	if len(sorted) > 0 {
		last = sorted[len(sorted)-1].ts
	}
	for _, q := range all {
		if !q.ended {
			q.end = max(q.end, last) // still running: as far as we know
		}
		if q.end > q.start {
			out = append(out, *q)
		}
	}
	return out
}

// trim drops events that ended before cutoff (monotonic).
func (pr *proc) trim(cutoff uint64) {
	pr.oldest = max(pr.oldest, cutoff)
	i := 0
	for i < len(pr.ranges) && pr.ranges[i].end < cutoff {
		i++
	}
	pr.ranges = pr.ranges[i:]
	gcut := uint64(int64(cutoff) + pr.offset)
	i = 0
	for i < len(pr.kernels) && pr.kernels[i].end < gcut {
		i++
	}
	pr.kernels = pr.kernels[i:]
	// Keep the last switch before the cutoff on each thread: it says which span
	// was current at the start of the buffer.
	i = 0
	for i < len(pr.switches) && pr.switches[i].ts < cutoff {
		i++
	}
	if i > 1000 {
		pr.switches = pr.switches[i-1000:]
	}
}

// eventsCopy is what a window needs, copied out under the lock.
type eventsCopy struct {
	kernels  []kernelEv
	ranges   []rangeEv
	switches []switchEv
	dropped  uint64
}

func (pr *proc) copyRange(start, end uint64, offset int64) eventsCopy {
	var c eventsCopy
	for _, rg := range pr.ranges {
		if rg.end >= start && rg.start <= end {
			c.ranges = append(c.ranges, rg)
		}
	}
	gs, ge := uint64(int64(start)+offset), uint64(int64(end)+offset)
	for _, k := range pr.kernels {
		if k.end >= gs && k.start <= ge {
			c.kernels = append(c.kernels, k)
		}
	}
	for _, s := range pr.switches {
		if s.ts <= end {
			c.switches = append(c.switches, s)
		}
	}
	c.dropped = pr.dropped
	return c
}

func uuid(parts ...string) uint64 {
	h := fnv.New64a()
	for _, p := range parts {
		h.Write([]byte(p))
		h.Write([]byte{0})
	}
	return h.Sum64() | 1 // never 0
}

type slice struct {
	track      uint64
	start, end uint64 // trace time (Unix ns)
	name       string
	flows      []uint64
	termFlows  []uint64
	notes      []annotation
}

// lanes assigns each slice of one row to a lane so slices in a lane don't
// overlap; it returns the lane per slice.
func lanes(starts, ends []uint64) []int {
	idx := make([]int, len(starts))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return starts[idx[a]] < starts[idx[b]] })
	var laneEnd []uint64
	out := make([]int, len(starts))
	for _, i := range idx {
		l := -1
		for j, e := range laneEnd {
			if e <= starts[i] {
				l = j
				break
			}
		}
		if l < 0 {
			l = len(laneEnd)
			laneEnd = append(laneEnd, 0)
		}
		laneEnd[l] = ends[i]
		out[i] = l
	}
	return out
}

// build turns a window's events into a Perfetto trace.
func (c eventsCopy) build(p *collect.Process, w window) []byte {
	tw := newTraceWriter()
	toUnix := func(mono uint64) uint64 { return uint64(int64(mono) + w.offset) } // CUPTI's clock is CLOCK_REALTIME
	_, tzOff := time.Unix(0, int64(toUnix(w.start))).Zone()
	tw.header(toUnix(w.start), int32(tzOff/60))
	service := p.Resource[0].Value
	root := uuid("proc", fmt.Sprint(p.PID))
	tw.track(root, 0, fmt.Sprintf("%s (pid %d)", service, p.PID), 0, true)
	reqRoot, stageRoot, gpuRoot, threadRoot := uuid("req"), uuid("stages"), uuid("gpu"), uuid("threads")
	tw.track(reqRoot, root, "Requests", 0, false)
	tw.track(stageRoot, root, "NVTX ranges", 1, false)
	tw.track(gpuRoot, root, "GPU", 2, false)
	tw.track(threadRoot, root, "Threads", 3, false)

	var slices []slice
	type trackInfo struct {
		parent uint64
		name   string
	}
	declared := map[uint64]trackInfo{}
	declare := func(uuid, parent uint64, name string, rank int32, explicit bool) uint64 {
		if _, ok := declared[uuid]; !ok {
			declared[uuid] = trackInfo{parent, name}
			order := uint64(orderLexicographic) // rows sorted by name: stages of a kind sit together
			if explicit {
				order = orderExplicit
			}
			tw.trackOrdered(uuid, parent, name, rank, order)
		}
		return uuid
	}

	// Requests: root spans in the window, from the span switches.
	{
		var reqs []requestInterval
		for _, s := range requestIntervals(c.switches) {
			if s.end >= w.start && s.start <= w.end {
				reqs = append(reqs, s)
			}
		}
		st, en := make([]uint64, len(reqs)), make([]uint64, len(reqs))
		for i, s := range reqs {
			st[i], en[i] = s.start, s.end
		}
		for i, l := range lanes(st, en) {
			s := reqs[i]
			t := declare(uuid("req", fmt.Sprint(l)), reqRoot, "request", int32(l), false)
			name := "request " + hex.EncodeToString(s.trace[:4])
			if s.span == w.span && w.reason == "slowest" {
				name += " (slowest)"
			}
			slices = append(slices, slice{track: t, start: toUnix(s.start), end: toUnix(s.end), name: name,
				notes: []annotation{{name: "trace_id", str: hex.EncodeToString(s.trace[:])},
					{name: "span_id", str: hex.EncodeToString(s.span[:])}}})
		}
	}

	// NVTX label rows: one row per label path, nested by path; occurrences on
	// lanes (several threads in one stage at once).
	labelTrack := func(key string) uint64 {
		parts := strings.Split(key, collect.LabelSep)
		parent := stageRoot
		for i := range parts {
			k := strings.Join(parts[:i+1], collect.LabelSep)
			u := uuid("label", k)
			declare(u, parent, parts[i], 0, false)
			parent = u
		}
		return parent
	}
	byRow := map[uint64][]int{}
	for i, rg := range c.ranges {
		if rg.labels == "" {
			continue
		}
		byRow[labelTrack(rg.labels)] = append(byRow[labelTrack(rg.labels)], i)
	}
	// Flows: kernel -> the range occurrence it was launched in.
	type occKey struct {
		tid    uint32
		labels string
	}
	occ := map[occKey][]int{} // range indices, by start
	for i, rg := range c.ranges {
		occ[occKey{rg.tid, rg.labels}] = append(occ[occKey{rg.tid, rg.labels}], i)
	}
	for _, list := range occ {
		sort.Slice(list, func(a, b int) bool { return c.ranges[list[a]].start < c.ranges[list[b]].start })
	}
	rangeFlows := make([][]uint64, len(c.ranges))
	kernelFlow := make([]uint64, len(c.kernels))
	var flowID uint64
	for i, k := range c.kernels {
		list := occ[occKey{k.launchTID, k.labels}]
		j := sort.Search(len(list), func(n int) bool { return c.ranges[list[n]].start > k.launchMono }) - 1
		if j >= 0 && c.ranges[list[j]].end >= k.launchMono {
			flowID++
			rangeFlows[list[j]] = append(rangeFlows[list[j]], flowID)
			kernelFlow[i] = flowID
		}
	}
	for row, idx := range byRow {
		st, en := make([]uint64, len(idx)), make([]uint64, len(idx))
		for n, i := range idx {
			st[n], en[n] = c.ranges[i].start, c.ranges[i].end
		}
		name := ""
		for n, l := range lanes(st, en) {
			rg := c.ranges[idx[n]]
			parts := strings.Split(rg.labels, collect.LabelSep)
			name = parts[len(parts)-1]
			t := row
			if l > 0 { // more lanes: siblings with the same name merge into one row
				t = declare(uuid("lane", fmt.Sprint(row), fmt.Sprint(l)), parentOf(rg.labels, stageRoot), name, 0, false)
			}
			notes := []annotation{{name: "thread", num: uint64(rg.tid), isNum: true}}
			if rg.span != [8]byte{} {
				notes = append(notes, annotation{name: "span_id", str: hex.EncodeToString(rg.span[:])})
			}
			slices = append(slices, slice{track: t, start: toUnix(rg.start), end: toUnix(rg.end), name: name,
				flows: rangeFlows[idx[n]], notes: notes})
		}
	}

	// Kernels: under the label row they were launched in ("GPU" sub-row), and
	// on their device and stream.
	kByRow := map[uint64][]int{}
	kByStream := map[uint64][]int{}
	for i, k := range c.kernels {
		var parent uint64
		if k.labels != "" {
			parent = labelTrack(k.labels)
		} else {
			parent = declare(uuid("nolabel"), stageRoot, "(outside NVTX ranges)", 1<<30, false)
		}
		row := declare(uuid("gpu-under", fmt.Sprint(parent)), parent, "GPU", 1<<30, false)
		kByRow[row] = append(kByRow[row], i)
		dev := declare(uuid("dev", fmt.Sprint(k.device)), gpuRoot, fmt.Sprintf("cuda:%d", k.device), int32(k.device), false)
		str := declare(uuid("stream", fmt.Sprint(k.device, k.ctx, k.str)), dev, fmt.Sprintf("stream %d (context %d)", k.str, k.ctx), int32(k.str), false)
		kByStream[str] = append(kByStream[str], i)
	}
	kernelSlices := func(rows map[uint64][]int, flows bool) {
		for row, idx := range rows {
			st, en := make([]uint64, len(idx)), make([]uint64, len(idx))
			for n, i := range idx {
				st[n], en[n] = c.kernels[i].start, c.kernels[i].end
			}
			for n, l := range lanes(st, en) {
				k := c.kernels[idx[n]]
				t := row
				if l > 0 { // a sibling with the same name: merged into the same row
					info := declared[row]
					t = declare(uuid("klane", fmt.Sprint(row), fmt.Sprint(l)), info.parent, info.name, 0, false)
				}
				s := slice{track: t, start: k.start, end: k.end, name: KernelName(k.name)}
				if flows { // details once per kernel: on its row under the label
					s.notes = []annotation{{name: "kernel", str: k.name}, {name: "stream", num: uint64(k.str), isNum: true},
						{name: "launch thread", num: uint64(k.launchTID), isNum: true}}
				}
				if flows && kernelFlow[idx[n]] != 0 {
					s.termFlows = []uint64{kernelFlow[idx[n]]}
				}
				slices = append(slices, s)
			}
		}
	}
	kernelSlices(kByRow, true)
	kernelSlices(kByStream, false)

	// Threads: each thread's ranges, nested as they were pushed.
	for _, rg := range c.ranges {
		if rg.labels == "" {
			continue
		}
		t := declare(uuid("thread", fmt.Sprint(rg.tid)), threadRoot, fmt.Sprintf("thread %d", rg.tid), 0, false)
		parts := strings.Split(rg.labels, collect.LabelSep)
		slices = append(slices, slice{track: t, start: toUnix(rg.start), end: toUnix(rg.end), name: parts[len(parts)-1]})
	}

	writeSlices(tw, slices)
	return tw.b
}

func parentOf(labels string, root uint64) uint64 {
	parts := strings.Split(labels, collect.LabelSep)
	if len(parts) == 1 {
		return root
	}
	return uuid("label", strings.Join(parts[:len(parts)-1], collect.LabelSep))
}

// writeSlices emits begin and end events in time order: ends before begins at
// the same time, outer slices begin first and end last.
func writeSlices(tw *traceWriter, slices []slice) {
	type ev struct {
		ts    uint64
		begin bool
		dur   uint64
		i     int
	}
	evs := make([]ev, 0, 2*len(slices))
	for i, s := range slices {
		if s.end <= s.start { // a zero-length slice would end before it begins in the sort below
			s.end = s.start + 1
			slices[i] = s
		}
		d := s.end - s.start
		evs = append(evs, ev{s.start, true, d, i}, ev{s.end, false, d, i})
	}
	sort.Slice(evs, func(a, b int) bool {
		x, y := evs[a], evs[b]
		if x.ts != y.ts {
			return x.ts < y.ts
		}
		if x.begin != y.begin {
			return !x.begin // ends first
		}
		if x.begin {
			return x.dur > y.dur // outer first
		}
		return x.dur < y.dur // inner ends first
	})
	for _, e := range evs {
		s := slices[e.i]
		tw.event(e.ts, s.track, e.begin, s.name, s.flows, s.termFlows, s.notes)
	}
}
