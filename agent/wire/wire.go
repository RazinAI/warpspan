// Package wire decodes the messages libwarpspan.so sends to the agent.
//
// The format is defined in capture/protocol.h and documented in docs/protocol.md.
// Every message is one SOCK_SEQPACKET datagram, little-endian.
package wire

import (
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
)

const (
	Magic uint32 = 0x4E505357 // "WSPN"
	// Version is what the capture library sends. Versions 1 (no NVTX labels)
	// and 2 (no timeline fields) are still accepted, from older libraries.
	Version              uint16 = 3
	HeaderSize                  = 16
	KernelsFixedSizeV1          = 16
	KernelRecordSizeV1          = 48
	KernelsFixedSize            = 20
	KernelRecordSizeV2          = 52
	KernelRecordSize            = 72
	NvtxTimesFixedSize          = 12
	NvtxRecordSize              = 20
	SpanParentsFixedSize        = 4
	SpanParentSize              = 32
	SpanNvtxRecordSize          = 44
	TimelineFixedSize           = 36
	TimelineEventSize           = 52
	NoPath               uint32 = 0xFFFFFFFF // record launched outside any NVTX range
	MaxMessage                  = 60 * 1024
	MaxNameLen                  = 2048 // the capture library truncates kernel names to this
	MaxNvtxDepth                = 32   // and records at most this many nested NVTX ranges
	MaxLabelLen                 = 256  // and truncates NVTX messages to this
)

// LabelSep joins Kernel.Labels into Kernel.LabelKey. NVTX messages are C
// strings, so they can't contain it.
const LabelSep = "\x00"

// Message types.
const (
	TypeHello         uint16 = 1
	TypeKernels       uint16 = 2
	TypeNvtxTimes     uint16 = 3
	TypeSpanParents   uint16 = 4
	TypeSpanNvtxTimes uint16 = 5
	TypeTimeline      uint16 = 6
	TypeControl       uint16 = 7 // agent -> library
)

// HelloControlKey is in the Hello of a library that reads Control messages.
const HelloControlKey = "warpspan.control"

// EncodeControl is the one message the agent sends: record, or stay idle.
func EncodeControl(record bool) []byte {
	b := make([]byte, HeaderSize+4)
	le.PutUint32(b[0:], Magic)
	le.PutUint16(b[4:], Version)
	le.PutUint16(b[6:], TypeControl)
	le.PutUint32(b[8:], 4)
	if record {
		le.PutUint32(b[HeaderSize:], 1)
	}
	return b
}

// ErrUnknownType is returned for a message type this agent doesn't know, from
// a newer capture library. The message can be skipped.
var ErrUnknownType = errors.New("wire: unknown message type")

// KV is one process metadata entry from a Hello message.
type KV struct {
	Key, Value string
}

// Hello is sent once per connection, before any kernels.
type Hello struct {
	PID   uint32
	Attrs []KV
}

// Kernel is one kernel execution, joined with the span that launched it.
type Kernel struct {
	Name    string
	StartNs uint64
	EndNs   uint64
	TraceID [16]byte
	SpanID  [8]byte // all zero: not linked to a span
	Device  uint32
	// Labels are the NVTX ranges open on the launching thread, outermost
	// first. Nil when the app has none or NVTX isn't routed to warpspan.
	Labels []string
	// LabelKey is Labels joined with LabelSep, computed once per path. The
	// collector reads only LabelKey: a producer must set both together.
	LabelKey string
	// Version 3: CUDA context and stream, and the launching thread and its
	// CLOCK_MONOTONIC time at launch (zero from older libraries).
	Context, Stream, LaunchTID uint32
	LaunchNs                   uint64
}

// Linked reports whether the kernel was launched inside a span.
func (k *Kernel) Linked() bool { return k.SpanID != [8]byte{} }

// Kernels is a batch of kernel executions.
type Kernels struct {
	PID uint32
	// DroppedTotal is the process's running total of records lost to CUPTI
	// buffer overflow or to the agent being busy.
	DroppedTotal uint64
	Records      []Kernel
}

// NvtxRange is the time a process spent inside one NVTX label path.
type NvtxRange struct {
	Labels   []string // outermost first
	LabelKey string   // Labels joined with LabelSep
	Ranges   uint64   // ranges of this path that ended since the last message
	SelfNs   uint64   // their time minus the time of ranges nested inside them
}

// NvtxTimes is a batch of NVTX range times.
type NvtxTimes struct {
	PID    uint32
	Ranges []NvtxRange
}

// Timeline event kinds.
const (
	EventRange  uint32 = 1 // an NVTX range on a thread
	EventSpan   uint32 = 2 // the span current on a thread changed
	EventIdle   uint32 = 3 // the library stopped recording at StartNs
	EventRecord uint32 = 4 // the library started recording again at StartNs
)

// TimelineEvent is one NVTX range, or one span switch, on a thread.
type TimelineEvent struct {
	TID      uint32
	Kind     uint32
	Labels   []string // the range's path, outermost first (EventRange)
	LabelKey string
	StartNs  uint64 // CLOCK_MONOTONIC
	EndNs    uint64 // EventRange only
	TraceID  [16]byte
	SpanID   [8]byte // span current at push (EventRange) or the new span (EventSpan); zero: none
}

// Timeline is a batch of timeline events. GPUClockNs and MonoNs were read
// back to back: a kernel time t is at t - GPUClockNs + MonoNs on the events'
// clock.
type Timeline struct {
	PID          uint32
	MonoNs       uint64
	GPUClockNs   uint64
	DroppedTotal uint64
	Events       []TimelineEvent
}

// SpanNvtxRange is the time a span's thread spent inside one NVTX path
// while the span was current.
type SpanNvtxRange struct {
	TraceID [16]byte
	SpanID  [8]byte
	NvtxRange
}

// SpanNvtxTimes is a batch of per-span NVTX range times.
type SpanNvtxTimes struct {
	PID    uint32
	Ranges []SpanNvtxRange
}

// SpanParent says span SpanID of trace TraceID is a child of ParentID.
type SpanParent struct {
	TraceID  [16]byte
	SpanID   [8]byte
	ParentID [8]byte
}

// SpanParents is a batch of span -> parent links reported by the bridges.
type SpanParents struct {
	PID   uint32
	Links []SpanParent
}

var le = binary.LittleEndian

// ErrShort is returned when a message ends before its declared contents.
var ErrShort = errors.New("wire: message too short")

// Decode parses one message. It returns *Hello, *Kernels, *NvtxTimes,
// *SpanParents, *SpanNvtxTimes or *Timeline.
func Decode(msg []byte) (any, error) {
	if len(msg) > MaxMessage {
		return nil, fmt.Errorf("wire: message of %d bytes exceeds %d", len(msg), MaxMessage)
	}
	if len(msg) < HeaderSize {
		return nil, ErrShort
	}
	if m := le.Uint32(msg[0:]); m != Magic {
		return nil, fmt.Errorf("wire: bad magic %#x", m)
	}
	version := le.Uint16(msg[4:])
	if version < 1 || version > Version {
		return nil, fmt.Errorf("wire: unsupported version %d", version)
	}
	typ := le.Uint16(msg[6:])
	n := int(le.Uint32(msg[8:]))
	pid := le.Uint32(msg[12:])
	payload := msg[HeaderSize:]
	if len(payload) != n {
		return nil, fmt.Errorf("wire: payload length %d, header says %d", len(payload), n)
	}
	r := reader{b: payload}
	var m any
	var err error
	switch typ {
	case TypeHello:
		m, err = decodeHello(&r, pid)
	case TypeKernels:
		m, err = decodeKernels(&r, pid, version)
	case TypeNvtxTimes:
		m, err = decodeNvtxTimes(&r, pid)
	case TypeSpanParents:
		m, err = decodeSpanParents(&r, pid)
	case TypeSpanNvtxTimes:
		m, err = decodeSpanNvtxTimes(&r, pid)
	case TypeTimeline:
		m, err = decodeTimeline(&r, pid)
	default:
		return nil, fmt.Errorf("%w %d", ErrUnknownType, typ)
	}
	if err == nil && len(r.b) != 0 {
		return nil, fmt.Errorf("wire: %d trailing bytes", len(r.b))
	}
	return m, err
}

func decodeHello(r *reader, pid uint32) (*Hello, error) {
	h := &Hello{PID: pid}
	count := r.u32()
	for i := uint32(0); i < count && r.err == nil; i++ {
		k, v := r.str16(), r.str16()
		if r.err == nil {
			h.Attrs = append(h.Attrs, KV{Key: k, Value: v})
		}
	}
	return h, r.err
}

func decodeKernels(r *reader, pid uint32, version uint16) (*Kernels, error) {
	k := &Kernels{PID: pid, DroppedTotal: r.u64()}
	nstrings := int(r.u32())
	npaths := 0
	if version >= 2 {
		npaths = int(r.u32())
	}
	nrecords := int(r.u32())
	if r.err != nil {
		return nil, r.err
	}
	recordSize := KernelRecordSizeV1
	switch {
	case version >= 3:
		recordSize = KernelRecordSize
	case version == 2:
		recordSize = KernelRecordSizeV2
	}
	// Counts come from the peer: bound them by the bytes actually present
	// before allocating (each string takes >= 2 bytes, each path >= 2, each
	// record recordSize).
	if nstrings*2+npaths*2+nrecords*recordSize > len(r.b) {
		return nil, ErrShort
	}
	strs, paths, pathKeys, err := decodeTables(r, nstrings, npaths)
	if err != nil {
		return nil, err
	}
	k.Records = make([]Kernel, 0, nrecords)
	for i := 0; i < nrecords && r.err == nil; i++ {
		var rec Kernel
		rec.StartNs = r.u64()
		rec.EndNs = r.u64()
		r.bytes(rec.TraceID[:])
		r.bytes(rec.SpanID[:])
		nameIdx := int(r.u32())
		rec.Device = r.u32()
		pathIdx := NoPath
		if version >= 2 {
			pathIdx = r.u32()
		}
		if version >= 3 {
			rec.Context, rec.Stream, rec.LaunchTID = r.u32(), r.u32(), r.u32()
			rec.LaunchNs = r.u64()
		}
		if r.err != nil {
			break
		}
		if nameIdx >= len(strs) {
			return nil, fmt.Errorf("wire: name index %d out of range (%d strings)", nameIdx, len(strs))
		}
		rec.Name = strs[nameIdx]
		if pathIdx != NoPath {
			if int64(pathIdx) >= int64(len(paths)) {
				return nil, fmt.Errorf("wire: path index %d out of range (%d paths)", pathIdx, len(paths))
			}
			rec.Labels = paths[pathIdx]
			rec.LabelKey = pathKeys[pathIdx]
		}
		k.Records = append(k.Records, rec)
	}
	return k, r.err
}

func decodeNvtxTimes(r *reader, pid uint32) (*NvtxTimes, error) {
	nstrings, npaths, nrecords := int(r.u32()), int(r.u32()), int(r.u32())
	if r.err != nil {
		return nil, r.err
	}
	if nstrings*2+npaths*2+nrecords*NvtxRecordSize > len(r.b) {
		return nil, ErrShort
	}
	_, paths, pathKeys, err := decodeTables(r, nstrings, npaths)
	if err != nil {
		return nil, err
	}
	t := &NvtxTimes{PID: pid, Ranges: make([]NvtxRange, 0, nrecords)}
	for i := 0; i < nrecords && r.err == nil; i++ {
		pathIdx := r.u32()
		rng := NvtxRange{Ranges: r.u64(), SelfNs: r.u64()}
		if r.err != nil {
			break
		}
		if int64(pathIdx) >= int64(len(paths)) {
			return nil, fmt.Errorf("wire: path index %d out of range (%d paths)", pathIdx, len(paths))
		}
		rng.Labels, rng.LabelKey = paths[pathIdx], pathKeys[pathIdx]
		t.Ranges = append(t.Ranges, rng)
	}
	return t, r.err
}

func decodeTimeline(r *reader, pid uint32) (*Timeline, error) {
	t := &Timeline{PID: pid, MonoNs: r.u64(), GPUClockNs: r.u64(), DroppedTotal: r.u64()}
	nstrings, npaths, nevents := int(r.u32()), int(r.u32()), int(r.u32())
	if r.err != nil {
		return nil, r.err
	}
	if nstrings*2+npaths*2+nevents*TimelineEventSize > len(r.b) {
		return nil, ErrShort
	}
	_, paths, pathKeys, err := decodeTables(r, nstrings, npaths)
	if err != nil {
		return nil, err
	}
	t.Events = make([]TimelineEvent, 0, nevents)
	for i := 0; i < nevents && r.err == nil; i++ {
		e := TimelineEvent{TID: r.u32(), Kind: r.u32()}
		pathIdx := r.u32()
		e.StartNs, e.EndNs = r.u64(), r.u64()
		r.bytes(e.TraceID[:])
		r.bytes(e.SpanID[:])
		if r.err != nil {
			break
		}
		if pathIdx != NoPath {
			if int64(pathIdx) >= int64(len(paths)) {
				return nil, fmt.Errorf("wire: path index %d out of range (%d paths)", pathIdx, len(paths))
			}
			e.Labels, e.LabelKey = paths[pathIdx], pathKeys[pathIdx]
		}
		t.Events = append(t.Events, e)
	}
	return t, r.err
}

func decodeSpanNvtxTimes(r *reader, pid uint32) (*SpanNvtxTimes, error) {
	nstrings, npaths, nrecords := int(r.u32()), int(r.u32()), int(r.u32())
	if r.err != nil {
		return nil, r.err
	}
	if nstrings*2+npaths*2+nrecords*SpanNvtxRecordSize > len(r.b) {
		return nil, ErrShort
	}
	_, paths, pathKeys, err := decodeTables(r, nstrings, npaths)
	if err != nil {
		return nil, err
	}
	t := &SpanNvtxTimes{PID: pid, Ranges: make([]SpanNvtxRange, 0, nrecords)}
	for i := 0; i < nrecords && r.err == nil; i++ {
		var rng SpanNvtxRange
		r.bytes(rng.TraceID[:])
		r.bytes(rng.SpanID[:])
		pathIdx := r.u32()
		rng.Ranges, rng.SelfNs = r.u64(), r.u64()
		if r.err != nil {
			break
		}
		if int64(pathIdx) >= int64(len(paths)) {
			return nil, fmt.Errorf("wire: path index %d out of range (%d paths)", pathIdx, len(paths))
		}
		rng.Labels, rng.LabelKey = paths[pathIdx], pathKeys[pathIdx]
		t.Ranges = append(t.Ranges, rng)
	}
	return t, r.err
}

func decodeSpanParents(r *reader, pid uint32) (*SpanParents, error) {
	n := int(r.u32())
	if r.err != nil {
		return nil, r.err
	}
	if n*SpanParentSize > len(r.b) {
		return nil, ErrShort
	}
	p := &SpanParents{PID: pid, Links: make([]SpanParent, n)}
	for i := range p.Links {
		r.bytes(p.Links[i].TraceID[:])
		r.bytes(p.Links[i].SpanID[:])
		r.bytes(p.Links[i].ParentID[:])
	}
	return p, r.err
}

// decodeTables reads the string and NVTX path tables of a Kernels or
// NvtxTimes payload.
func decodeTables(r *reader, nstrings, npaths int) (strs []string, paths [][]string, pathKeys []string, err error) {
	strs = make([]string, 0, nstrings)
	for i := 0; i < nstrings && r.err == nil; i++ {
		s := r.str16()
		if len(s) > MaxNameLen {
			return nil, nil, nil, fmt.Errorf("wire: string of %d bytes exceeds %d", len(s), MaxNameLen)
		}
		strs = append(strs, s)
	}
	paths = make([][]string, 0, npaths)
	pathKeys = make([]string, 0, npaths)
	for i := 0; i < npaths && r.err == nil; i++ {
		depth := int(r.u16())
		if depth == 0 || depth > MaxNvtxDepth {
			return nil, nil, nil, fmt.Errorf("wire: NVTX path depth %d out of range", depth)
		}
		p := make([]string, 0, depth)
		for j := 0; j < depth && r.err == nil; j++ {
			idx := int(r.u32())
			if r.err == nil && idx >= len(strs) {
				return nil, nil, nil, fmt.Errorf("wire: label index %d out of range (%d strings)", idx, len(strs))
			}
			if r.err == nil {
				if len(strs[idx]) > MaxLabelLen {
					return nil, nil, nil, fmt.Errorf("wire: NVTX label of %d bytes exceeds %d", len(strs[idx]), MaxLabelLen)
				}
				// The library never sends these; they would break LabelKey.
				if strs[idx] == "" || strings.Contains(strs[idx], LabelSep) {
					return nil, nil, nil, fmt.Errorf("wire: NVTX label %q is empty or contains NUL", strs[idx])
				}
				p = append(p, strs[idx])
			}
		}
		paths = append(paths, p)
		pathKeys = append(pathKeys, strings.Join(p, LabelSep))
	}
	return strs, paths, pathKeys, r.err
}

type reader struct {
	b   []byte
	err error
}

func (r *reader) take(n int) []byte {
	if r.err != nil {
		return nil
	}
	if len(r.b) < n {
		r.err = ErrShort
		return nil
	}
	out := r.b[:n]
	r.b = r.b[n:]
	return out
}

func (r *reader) u16() uint16 {
	if b := r.take(2); b != nil {
		return le.Uint16(b)
	}
	return 0
}

func (r *reader) u32() uint32 {
	if b := r.take(4); b != nil {
		return le.Uint32(b)
	}
	return 0
}

func (r *reader) u64() uint64 {
	if b := r.take(8); b != nil {
		return le.Uint64(b)
	}
	return 0
}

func (r *reader) bytes(dst []byte) {
	if b := r.take(len(dst)); b != nil {
		copy(dst, b)
	}
}

func (r *reader) str16() string {
	n := int(r.u16())
	if b := r.take(n); b != nil {
		return string(b)
	}
	return ""
}
