package wire

import "strings"

// Encoders mirror what libwarpspan.so sends. They are used by tests only.

func header(typ uint16, pid uint32, payloadLen int) []byte {
	return headerV(Version, typ, pid, payloadLen)
}

func headerV(version, typ uint16, pid uint32, payloadLen int) []byte {
	b := make([]byte, HeaderSize, HeaderSize+payloadLen)
	le.PutUint32(b[0:], Magic)
	le.PutUint16(b[4:], version)
	le.PutUint16(b[6:], typ)
	le.PutUint32(b[8:], uint32(payloadLen))
	le.PutUint32(b[12:], pid)
	return b
}

func appendStr16(b []byte, s string) []byte {
	b = le.AppendUint16(b, uint16(len(s)))
	return append(b, s...)
}

// EncodeHello encodes a Hello message.
func EncodeHello(h *Hello) []byte {
	p := le.AppendUint32(nil, uint32(len(h.Attrs)))
	for _, kv := range h.Attrs {
		p = appendStr16(p, kv.Key)
		p = appendStr16(p, kv.Value)
	}
	return append(header(TypeHello, h.PID, len(p)), p...)
}

// EncodeKernels encodes a version 3 Kernels message (strings and label paths
// are interned per message).
func EncodeKernels(k *Kernels) []byte {
	strIndex := map[string]uint32{}
	var strs []string
	intern := func(s string) uint32 {
		if i, ok := strIndex[s]; ok {
			return i
		}
		strIndex[s] = uint32(len(strs))
		strs = append(strs, s)
		return strIndex[s]
	}
	pathIndex := map[string]uint32{}
	var paths [][]uint32
	recPath := make([]uint32, len(k.Records))
	for i, r := range k.Records {
		intern(r.Name)
		recPath[i] = NoPath
		if len(r.Labels) == 0 {
			continue
		}
		key := strings.Join(r.Labels, LabelSep)
		idx, ok := pathIndex[key]
		if !ok {
			p := make([]uint32, len(r.Labels))
			for j, l := range r.Labels {
				p[j] = intern(l)
			}
			idx = uint32(len(paths))
			paths = append(paths, p)
			pathIndex[key] = idx
		}
		recPath[i] = idx
	}
	p := le.AppendUint64(nil, k.DroppedTotal)
	p = le.AppendUint32(p, uint32(len(strs)))
	p = le.AppendUint32(p, uint32(len(paths)))
	p = le.AppendUint32(p, uint32(len(k.Records)))
	for _, s := range strs {
		p = appendStr16(p, s)
	}
	for _, path := range paths {
		p = le.AppendUint16(p, uint16(len(path)))
		for _, i := range path {
			p = le.AppendUint32(p, i)
		}
	}
	for i, r := range k.Records {
		p = le.AppendUint64(p, r.StartNs)
		p = le.AppendUint64(p, r.EndNs)
		p = append(p, r.TraceID[:]...)
		p = append(p, r.SpanID[:]...)
		p = le.AppendUint32(p, strIndex[r.Name])
		p = le.AppendUint32(p, r.Device)
		p = le.AppendUint32(p, recPath[i])
		p = le.AppendUint32(p, r.Context)
		p = le.AppendUint32(p, r.Stream)
		p = le.AppendUint32(p, r.LaunchTID)
		p = le.AppendUint64(p, r.LaunchNs)
	}
	return append(header(TypeKernels, k.PID, len(p)), p...)
}

// EncodeKernelsV1 encodes a version 1 Kernels message, as libraries from
// before NVTX labels send it. Labels are not encoded.
func EncodeKernelsV1(k *Kernels) []byte {
	index := map[string]uint32{}
	var names []string
	for _, r := range k.Records {
		if _, ok := index[r.Name]; !ok {
			index[r.Name] = uint32(len(names))
			names = append(names, r.Name)
		}
	}
	p := le.AppendUint64(nil, k.DroppedTotal)
	p = le.AppendUint32(p, uint32(len(names)))
	p = le.AppendUint32(p, uint32(len(k.Records)))
	for _, n := range names {
		p = appendStr16(p, n)
	}
	for _, r := range k.Records {
		p = le.AppendUint64(p, r.StartNs)
		p = le.AppendUint64(p, r.EndNs)
		p = append(p, r.TraceID[:]...)
		p = append(p, r.SpanID[:]...)
		p = le.AppendUint32(p, index[r.Name])
		p = le.AppendUint32(p, r.Device)
	}
	return append(headerV(1, TypeKernels, k.PID, len(p)), p...)
}

// EncodeNvtxTimes encodes an NvtxTimes message, one path per range.
func EncodeNvtxTimes(t *NvtxTimes) []byte {
	strIndex := map[string]uint32{}
	var strs []string
	paths := make([][]uint32, len(t.Ranges))
	for i, r := range t.Ranges {
		for _, l := range r.Labels {
			if _, ok := strIndex[l]; !ok {
				strIndex[l] = uint32(len(strs))
				strs = append(strs, l)
			}
			paths[i] = append(paths[i], strIndex[l])
		}
	}
	p := le.AppendUint32(nil, uint32(len(strs)))
	p = le.AppendUint32(p, uint32(len(paths)))
	p = le.AppendUint32(p, uint32(len(t.Ranges)))
	for _, s := range strs {
		p = appendStr16(p, s)
	}
	for _, path := range paths {
		p = le.AppendUint16(p, uint16(len(path)))
		for _, i := range path {
			p = le.AppendUint32(p, i)
		}
	}
	for i, r := range t.Ranges {
		p = le.AppendUint32(p, uint32(i))
		p = le.AppendUint64(p, r.Ranges)
		p = le.AppendUint64(p, r.SelfNs)
	}
	return append(header(TypeNvtxTimes, t.PID, len(p)), p...)
}

// EncodeSpanParents encodes a SpanParents message.
func EncodeSpanParents(p *SpanParents) []byte {
	b := le.AppendUint32(nil, uint32(len(p.Links)))
	for _, l := range p.Links {
		b = append(b, l.TraceID[:]...)
		b = append(b, l.SpanID[:]...)
		b = append(b, l.ParentID[:]...)
	}
	return append(header(TypeSpanParents, p.PID, len(b)), b...)
}

// EncodeSpanNvtxTimes encodes a SpanNvtxTimes message, one path per range.
func EncodeSpanNvtxTimes(t *SpanNvtxTimes) []byte {
	plain := &NvtxTimes{PID: t.PID}
	for _, r := range t.Ranges {
		plain.Ranges = append(plain.Ranges, r.NvtxRange)
	}
	m := EncodeNvtxTimes(plain) // same tables; records differ
	recStart := len(m) - len(t.Ranges)*NvtxRecordSize
	p := append([]byte(nil), m[HeaderSize:recStart]...)
	for i, r := range t.Ranges {
		p = append(p, r.TraceID[:]...)
		p = append(p, r.SpanID[:]...)
		p = le.AppendUint32(p, uint32(i))
		p = le.AppendUint64(p, r.Ranges)
		p = le.AppendUint64(p, r.SelfNs)
	}
	return append(header(TypeSpanNvtxTimes, t.PID, len(p)), p...)
}

// EncodeTimeline encodes a Timeline message, one path per range event.
func EncodeTimeline(t *Timeline) []byte {
	strIndex := map[string]uint32{}
	var strs []string
	var paths [][]uint32
	pathOf := make([]uint32, len(t.Events))
	for i, e := range t.Events {
		pathOf[i] = NoPath
		if len(e.Labels) == 0 {
			continue
		}
		var path []uint32
		for _, l := range e.Labels {
			if _, ok := strIndex[l]; !ok {
				strIndex[l] = uint32(len(strs))
				strs = append(strs, l)
			}
			path = append(path, strIndex[l])
		}
		pathOf[i] = uint32(len(paths))
		paths = append(paths, path)
	}
	p := le.AppendUint64(nil, t.MonoNs)
	p = le.AppendUint64(p, t.GPUClockNs)
	p = le.AppendUint64(p, t.DroppedTotal)
	p = le.AppendUint32(p, uint32(len(strs)))
	p = le.AppendUint32(p, uint32(len(paths)))
	p = le.AppendUint32(p, uint32(len(t.Events)))
	for _, s := range strs {
		p = appendStr16(p, s)
	}
	for _, path := range paths {
		p = le.AppendUint16(p, uint16(len(path)))
		for _, i := range path {
			p = le.AppendUint32(p, i)
		}
	}
	for i, e := range t.Events {
		p = le.AppendUint32(p, e.TID)
		p = le.AppendUint32(p, e.Kind)
		p = le.AppendUint32(p, pathOf[i])
		p = le.AppendUint64(p, e.StartNs)
		p = le.AppendUint64(p, e.EndNs)
		p = append(p, e.TraceID[:]...)
		p = append(p, e.SpanID[:]...)
	}
	return append(header(TypeTimeline, t.PID, len(p)), p...)
}
