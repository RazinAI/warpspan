package timeline

// Perfetto trace encoding (protos/perfetto/trace, Perfetto v59.1), hand-written
// with protowire for the few messages used: Trace, TracePacket, TrackDescriptor,
// TrackEvent, InternedData and DebugAnnotation. Field numbers are from those
// protos.

import (
	"google.golang.org/protobuf/encoding/protowire"
)

const (
	fTracePacket = 1 // Trace.packet

	fPacketTimestamp   = 8
	fPacketSequenceID  = 10 // trusted_packet_sequence_id
	fPacketTrackEvent  = 11
	fPacketInterned    = 12
	fPacketSeqFlags    = 13
	fPacketTrackDescr  = 60
	fPacketClockSnap   = 6
	fPacketSystemInfo  = 45
	fClockSnapClocks   = 1
	fClockSnapPrimary  = 2
	fClockID           = 1
	fClockTimestamp    = 2
	clockRealtime      = 1
	clockBoottime      = 6
	fSysInfoTZ         = 7 // SystemInfo.timezone_off_mins
	seqIncrementalClrd = 1 // SEQ_INCREMENTAL_STATE_CLEARED
	seqNeedsIncr       = 2 // SEQ_NEEDS_INCREMENTAL_STATE

	fTrackUUID         = 1
	fTrackName         = 2
	fTrackParentUUID   = 5
	fTrackChildOrder   = 11
	fTrackRank         = 12
	orderLexicographic = 1
	orderExplicit      = 3

	fEventDebug      = 4
	fEventType       = 9
	fEventNameIID    = 10
	fEventTrackUUID  = 11
	fEventFlowIDs    = 47
	fEventTermFlows  = 48
	typeSliceBegin   = 1
	typeSliceEnd     = 2
	fInternedEvNames = 2 // InternedData.event_names
	fEventNameIIDTag = 1 // EventName.iid
	fEventNameName   = 2

	fDebugName   = 10
	fDebugString = 6
	fDebugUint   = 3
)

const sequenceID = 1

// traceWriter accumulates a Perfetto trace in memory.
type traceWriter struct {
	b     []byte
	names map[string]uint64 // interned event names
	first bool
}

func newTraceWriter() *traceWriter { return &traceWriter{names: map[string]uint64{}, first: true} }

func (w *traceWriter) packet(body []byte) {
	w.b = protowire.AppendTag(w.b, fTracePacket, protowire.BytesType)
	w.b = protowire.AppendBytes(w.b, body)
}

func appendString(b []byte, num protowire.Number, s string) []byte {
	b = protowire.AppendTag(b, num, protowire.BytesType)
	return protowire.AppendString(b, s)
}

func appendVarint(b []byte, num protowire.Number, v uint64) []byte {
	b = protowire.AppendTag(b, num, protowire.VarintType)
	return protowire.AppendVarint(b, v)
}

// header says that trace time is Unix time (realtime) and in which time zone
// the agent runs, so the viewer can show wall-clock times like Grafana does.
func (w *traceWriter) header(ts uint64, tzOffMins int32) {
	var cs []byte
	for _, id := range []uint64{clockBoottime, clockRealtime} {
		var c []byte
		c = appendVarint(c, fClockID, id)
		c = appendVarint(c, fClockTimestamp, ts)
		cs = protowire.AppendTag(cs, fClockSnapClocks, protowire.BytesType)
		cs = protowire.AppendBytes(cs, c)
	}
	cs = appendVarint(cs, fClockSnapPrimary, clockBoottime)
	var p []byte
	p = appendVarint(p, fPacketSequenceID, sequenceID)
	p = protowire.AppendTag(p, fPacketClockSnap, protowire.BytesType)
	p = protowire.AppendBytes(p, cs)
	w.packet(p)
	var si []byte
	si = appendVarint(si, fSysInfoTZ, uint64(int64(tzOffMins)))
	p = appendVarint(nil, fPacketSequenceID, sequenceID)
	p = protowire.AppendTag(p, fPacketSystemInfo, protowire.BytesType)
	p = protowire.AppendBytes(p, si)
	w.packet(p)
}

// track describes a track: a row, nested under parent (0: top level). rank
// orders siblings when the parent asks for explicit ordering.
func (w *traceWriter) track(uuid, parent uint64, name string, rank int32, explicitChildren bool) {
	w.trackOrdered(uuid, parent, name, rank, map[bool]uint64{true: orderExplicit, false: 0}[explicitChildren])
}

// trackOrdered is track with a child ordering (0: Perfetto's default).
func (w *traceWriter) trackOrdered(uuid, parent uint64, name string, rank int32, childOrder uint64) {
	var d []byte
	d = appendVarint(d, fTrackUUID, uuid)
	if parent != 0 {
		d = appendVarint(d, fTrackParentUUID, parent)
	}
	d = appendString(d, fTrackName, name)
	if childOrder != 0 {
		d = appendVarint(d, fTrackChildOrder, childOrder)
	}
	d = appendVarint(d, fTrackRank, uint64(int64(rank))) // int32 as varint (two's complement)
	var p []byte
	p = appendVarint(p, fPacketSequenceID, sequenceID)
	p = protowire.AppendTag(p, fPacketTrackDescr, protowire.BytesType)
	p = protowire.AppendBytes(p, d)
	w.packet(p)
}

type annotation struct {
	name  string
	str   string
	num   uint64
	isNum bool
}

// slice writes a slice begin or end event at ts on track.
func (w *traceWriter) event(ts uint64, track uint64, begin bool, name string, flows, termFlows []uint64,
	notes []annotation) {
	var p []byte
	p = appendVarint(p, fPacketTimestamp, ts)
	p = appendVarint(p, fPacketSequenceID, sequenceID)
	var e []byte
	e = appendVarint(e, fEventTrackUUID, track)
	if begin {
		e = appendVarint(e, fEventType, typeSliceBegin)
		iid, ok := w.names[name]
		if !ok {
			iid = uint64(len(w.names) + 1)
			w.names[name] = iid
			var en []byte
			en = appendVarint(en, fEventNameIIDTag, iid)
			en = appendString(en, fEventNameName, name)
			var in []byte
			in = protowire.AppendTag(in, fInternedEvNames, protowire.BytesType)
			in = protowire.AppendBytes(in, en)
			p = protowire.AppendTag(p, fPacketInterned, protowire.BytesType)
			p = protowire.AppendBytes(p, in)
		}
		e = appendVarint(e, fEventNameIID, iid)
		for _, f := range flows {
			e = protowire.AppendTag(e, fEventFlowIDs, protowire.Fixed64Type)
			e = protowire.AppendFixed64(e, f)
		}
		for _, f := range termFlows {
			e = protowire.AppendTag(e, fEventTermFlows, protowire.Fixed64Type)
			e = protowire.AppendFixed64(e, f)
		}
		for _, n := range notes {
			var d []byte
			d = appendString(d, fDebugName, n.name)
			if n.isNum {
				d = appendVarint(d, fDebugUint, n.num)
			} else {
				d = appendString(d, fDebugString, n.str)
			}
			e = protowire.AppendTag(e, fEventDebug, protowire.BytesType)
			e = protowire.AppendBytes(e, d)
		}
	} else {
		e = appendVarint(e, fEventType, typeSliceEnd)
	}
	p = protowire.AppendTag(p, fPacketTrackEvent, protowire.BytesType)
	p = protowire.AppendBytes(p, e)
	flags := uint64(seqNeedsIncr)
	if w.first {
		flags |= seqIncrementalClrd
		w.first = false
	}
	p = appendVarint(p, fPacketSeqFlags, flags)
	w.packet(p)
}
