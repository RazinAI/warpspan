package otlp

import (
	"context"
	"encoding/hex"
	"net"
	"strings"
	"testing"
	"time"

	collectorpb "go.opentelemetry.io/proto/otlp/collector/profiles/v1development"
	profilespb "go.opentelemetry.io/proto/otlp/profiles/v1development"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"
	"google.golang.org/protobuf/proto"

	"github.com/RazinAI/warpspan/agent/collect"
)

const torchKernel = "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAFunctor_addIfEESt5arrayIPcLm3EEEEviT0_T1_"

func testSnapshot() *collect.Snapshot {
	trace, _ := hex.DecodeString("0af7651916cd43dd8448eb211c80319c")
	span, _ := hex.DecodeString("b7ad6b7169203331")
	var k collect.Key
	k.Name = torchKernel
	copy(k.TraceID[:], trace)
	copy(k.SpanID[:], span)
	start := time.Unix(1700000000, 0)
	return &collect.Snapshot{
		Start: start,
		End:   start.Add(10 * time.Second),
		Processes: []collect.ProcessSnapshot{{
			Process: &collect.Process{PID: 7, Resource: []collect.Attr{{Key: "service.name", Value: "infer"}, {Key: "process.pid", Value: "7"}}},
			Samples: map[collect.Key]collect.Stat{
				k:                     {Count: 3, TotalNs: 3000},
				{Name: "_Z3addiPfS_"}: {Count: 1, TotalNs: 500},
			},
		}},
	}
}

// TestBuildPyroscopeInvariants checks the properties Pyroscope's OTLP converter
// (pkg/ingester/otlp/convert.go, v2.4.x) relies on.
func TestBuildPyroscopeInvariants(t *testing.T) {
	req := Build(testSnapshot(), Options{ScopeVersion: "test"})
	if req == nil {
		t.Fatal("nil request")
	}
	d := req.Dictionary
	str := func(i int32) string {
		if i < 0 || int(i) >= len(d.StringTable) {
			t.Fatalf("string index %d out of range", i)
		}
		return d.StringTable[i]
	}

	if d.StringTable[0] != "" || !proto.Equal(d.LinkTable[0], &profilespb.Link{}) ||
		!proto.Equal(d.StackTable[0], &profilespb.Stack{}) || !proto.Equal(d.MappingTable[0], &profilespb.Mapping{}) {
		t.Fatal("dictionary tables must start with a zero entry")
	}

	if len(req.ResourceProfiles) != 1 {
		t.Fatalf("want 1 resource, got %d", len(req.ResourceProfiles))
	}
	rp := req.ResourceProfiles[0]
	if a := rp.Resource.Attributes[0]; a.Key != "service.name" || a.Value.GetStringValue() != "infer" {
		t.Fatalf("service.name missing: %v", rp.Resource.Attributes)
	}
	profiles := rp.ScopeProfiles[0].Profiles
	if len(profiles) != 3 {
		t.Fatalf("want 3 profiles, got %d", len(profiles))
	}
	if typ := str(profiles[2].SampleType.TypeStrindex); typ != KernelTimeSampleType {
		t.Fatalf("last profile is %q, want the kernel view", typ)
	}
	profiles = profiles[:2]

	wantTypes := []string{"gpu_time:nanoseconds:gpu:nanoseconds", "kernel_launches:count:gpu:nanoseconds"}
	var sawLink bool
	for i, p := range profiles {
		// Pyroscope: profile type = type:unit:periodType:periodUnit, name = periodType (needs Period != 0).
		typ := str(p.SampleType.TypeStrindex) + ":" + str(p.SampleType.UnitStrindex) + ":" +
			str(p.PeriodType.TypeStrindex) + ":" + str(p.PeriodType.UnitStrindex)
		if typ != wantTypes[i] || p.Period == 0 {
			t.Fatalf("profile %d type %q period %d", i, typ, p.Period)
		}
		if len(p.Samples) != 2 {
			t.Fatalf("profile %d: want 2 samples, got %d", i, len(p.Samples))
		}
		for _, s := range p.Samples {
			if len(s.Values) != 1 {
				t.Fatal("each sample needs exactly one value (one sample type per profile)")
			}
			stack := d.StackTable[s.StackIndex]
			if len(stack.LocationIndices) != 2 {
				t.Fatalf("stack %v", stack.LocationIndices)
			}
			var frames []string
			for _, li := range stack.LocationIndices {
				loc := d.LocationTable[li]
				if int(loc.MappingIndex) >= len(d.MappingTable) || len(loc.Lines) != 1 || loc.Lines[0].FunctionIndex <= 0 {
					t.Fatalf("bad location %v", loc)
				}
				frames = append(frames, str(d.FunctionTable[loc.Lines[0].FunctionIndex].NameStrindex))
			}
			if frames[1] != "cuda:0" {
				t.Fatalf("root frame %q", frames[1])
			}
			if s.LinkIndex != 0 {
				sawLink = true
				l := d.LinkTable[s.LinkIndex]
				if hex.EncodeToString(l.TraceId) != "0af7651916cd43dd8448eb211c80319c" || hex.EncodeToString(l.SpanId) != "b7ad6b7169203331" {
					t.Fatalf("bad link %x %x", l.TraceId, l.SpanId)
				}
				if strings.HasPrefix(frames[0], "_Z") || !strings.Contains(frames[0], "vectorized_elementwise_kernel") {
					t.Fatalf("kernel name not demangled: %q", frames[0])
				}
			}
		}
	}
	if !sawLink {
		t.Fatal("linked kernel has no link")
	}
	t.Logf("demangled frame: %s", kernelFrame(torchKernel))
}

func TestBuildEmpty(t *testing.T) {
	if req := Build(&collect.Snapshot{}, Options{}); req != nil {
		t.Fatal("expected nil for empty snapshot")
	}
}

type fakeReceiver struct {
	collectorpb.UnimplementedProfilesServiceServer
	got     chan *collectorpb.ExportProfilesServiceRequest
	headers chan metadata.MD
}

func (f *fakeReceiver) Export(ctx context.Context, req *collectorpb.ExportProfilesServiceRequest) (*collectorpb.ExportProfilesServiceResponse, error) {
	md, _ := metadata.FromIncomingContext(ctx)
	f.headers <- md
	f.got <- req
	return &collectorpb.ExportProfilesServiceResponse{}, nil
}

func TestExportOverGRPC(t *testing.T) {
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := grpc.NewServer()
	recv := &fakeReceiver{got: make(chan *collectorpb.ExportProfilesServiceRequest, 1), headers: make(chan metadata.MD, 1)}
	collectorpb.RegisterProfilesServiceServer(srv, recv)
	go func() { _ = srv.Serve(lis) }()
	defer srv.Stop()

	exp, err := NewExporter("http://"+lis.Addr().String(), map[string]string{"x-scope-orgid": "tenant1"})
	if err != nil {
		t.Fatal(err)
	}
	defer exp.Close()

	req := Build(testSnapshot(), Options{})
	if err := exp.Export(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	got := <-recv.got
	if !proto.Equal(got, req) {
		t.Fatal("received request differs from sent request")
	}
	if md := <-recv.headers; len(md.Get("x-scope-orgid")) != 1 || md.Get("x-scope-orgid")[0] != "tenant1" {
		t.Fatalf("header not sent: %v", md)
	}
}

func TestParseEndpoint(t *testing.T) {
	tests := []struct {
		in     string
		target string
		tls    bool
		err    bool
	}{
		{"http://collector:4317", "collector:4317", false, false},
		{"https://otlp.example.com:443/", "otlp.example.com:443", true, false},
		{"collector:4317", "collector:4317", true, false},
		{"http://collector:4318/v1/profiles", "", false, true},
		{"", "", false, true},
	}
	for _, tt := range tests {
		target, useTLS, err := parseEndpoint(tt.in)
		if (err != nil) != tt.err || target != tt.target || useTLS != tt.tls {
			t.Errorf("parseEndpoint(%q) = %q, %v, %v", tt.in, target, useTLS, err)
		}
	}
}

// NVTX labels become frames between the root and the kernel:
// cuda:0 -> outer range -> inner range -> kernel.
func TestBuildNvtxStack(t *testing.T) {
	start := time.Unix(1700000000, 0)
	labels := []string{"infer s3 f120", "layer conv1"}
	s := &collect.Snapshot{Start: start, End: start.Add(time.Second), Processes: []collect.ProcessSnapshot{{
		Process: &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "argus"}}},
		Samples: map[collect.Key]collect.Stat{
			{Name: "sgemm", Labels: strings.Join(labels, collect.LabelSep)}: {Count: 2, TotalNs: 200},
			{Name: "sgemm"}: {Count: 1, TotalNs: 100},
		},
	}}}
	req := Build(s, Options{})
	d := req.Dictionary
	var stacks [][]string
	for _, smp := range req.ResourceProfiles[0].ScopeProfiles[0].Profiles[0].Samples {
		var frames []string
		for _, li := range d.StackTable[smp.StackIndex].LocationIndices {
			frames = append(frames, d.StringTable[d.FunctionTable[d.LocationTable[li].Lines[0].FunctionIndex].NameStrindex])
		}
		stacks = append(stacks, frames)
	}
	want := map[string]bool{
		"sgemm|cuda:0":                           true,
		"sgemm|layer conv1|infer s3 f120|cuda:0": true,
	}
	if len(stacks) != 2 {
		t.Fatalf("got %d stacks", len(stacks))
	}
	for _, st := range stacks {
		if !want[strings.Join(st, "|")] {
			t.Fatalf("unexpected stack (leaf first) %q", st)
		}
	}
}

// A process with more samples than Pyroscope accepts in one profile is split
// over several profile pairs, without losing any sample.
func TestBuildSplitsLargeProfiles(t *testing.T) {
	start := time.Unix(1700000000, 0)
	n := 2*MaxSamplesPerProfile + 123
	samples := make(map[collect.Key]collect.Stat, n)
	for i := 0; i < n; i++ {
		var k collect.Key
		k.Name = "k"
		k.SpanID = [8]byte{byte(i), byte(i >> 8), byte(i >> 16), 1}
		samples[k] = collect.Stat{Count: 1, TotalNs: 10}
	}
	s := &collect.Snapshot{Start: start, End: start.Add(time.Second), Processes: []collect.ProcessSnapshot{{
		Process: &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "big"}}},
		Samples: samples,
	}}}
	profiles := Build(s, Options{}).ResourceProfiles[0].ScopeProfiles[0].Profiles
	if len(profiles) != 7 || len(profiles[6].Samples) != 1 {
		t.Fatalf("want 3 profile pairs and a kernel view of one kernel, got %d profiles", len(profiles))
	}
	profiles = profiles[:6]
	total := 0
	for i, p := range profiles {
		if len(p.Samples) > MaxSamplesPerProfile {
			t.Fatalf("profile %d has %d samples", i, len(p.Samples))
		}
		if i%2 == 0 {
			total += len(p.Samples)
		}
	}
	if total != n {
		t.Fatalf("time profiles hold %d samples, want %d", total, n)
	}
}

// Export requests stay small however many samples a process has.
func TestBuildRequestsChunks(t *testing.T) {
	start := time.Unix(1700000000, 0)
	n := 2*MaxSamplesPerProfile + 7
	samples := make(map[collect.Key]collect.Stat, n)
	for i := 0; i < n; i++ {
		var k collect.Key
		k.Name = "k"
		k.SpanID = [8]byte{byte(i), byte(i >> 8), byte(i >> 16), 1}
		samples[k] = collect.Stat{Count: 1, TotalNs: 10}
	}
	s := &collect.Snapshot{Start: start, End: start.Add(time.Second), Processes: []collect.ProcessSnapshot{
		{Process: &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "a"}}}, Samples: samples},
		{Process: &collect.Process{PID: 2, Resource: []collect.Attr{{Key: "service.name", Value: "b"}}},
			Samples: map[collect.Key]collect.Stat{{Name: "x"}: {Count: 1, TotalNs: 1}}},
	}}
	reqs := BuildRequests(s, Options{})
	if len(reqs) != 4 { // 3 for process 1, 1 for process 2
		t.Fatalf("got %d requests", len(reqs))
	}
	total := 0
	// Pyroscope keeps one profile per series and timestamp: the chunks of one
	// process must not share a time.
	times := map[string]bool{}
	for _, r := range reqs {
		if len(r.ResourceProfiles) != 1 {
			t.Fatal("one process per request")
		}
		key := r.ResourceProfiles[0].Resource.Attributes[0].Value.GetStringValue() + "@" +
			time.Unix(0, int64(r.ResourceProfiles[0].ScopeProfiles[0].Profiles[0].TimeUnixNano)).String()
		if times[key] {
			t.Fatalf("two chunks of one process share timestamp %s", key)
		}
		times[key] = true
		p := r.ResourceProfiles[0].ScopeProfiles[0].Profiles
		if len(p) != 3 || len(p[0].Samples) > MaxSamplesPerProfile {
			t.Fatalf("request has %d profiles, %d samples", len(p), len(p[0].Samples))
		}
		total += len(p[0].Samples)
		if sz := proto.Size(r); sz > 2<<20 {
			t.Fatalf("request of %d bytes", sz)
		}
	}
	if total != n+1 {
		t.Fatalf("requests hold %d samples, want %d", total, n+1)
	}
}

// The kernel view has each kernel once per device, whatever launched it.
func TestBuildKernelProfile(t *testing.T) {
	start := time.Unix(1700000000, 0)
	key := func(name string, labels ...string) collect.Key {
		return collect.Key{Name: name, Labels: strings.Join(labels, collect.LabelSep)}
	}
	s := &collect.Snapshot{Start: start, End: start.Add(time.Second), Processes: []collect.ProcessSnapshot{{
		Process: &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "a"}}},
		Samples: map[collect.Key]collect.Stat{
			key("gemm", "[spans 0123456789ab · typical]", "infer", "conv1"): {Count: 1, TotalNs: 10},
			key("gemm", "[spans 0123456789ab · slow]", "infer", "conv1"):    {Count: 1, TotalNs: 5},
			key("gemm", "infer", "conv2"):                                   {Count: 1, TotalNs: 3},
			key("gemm", "[spans 0123456789ab · typical]"):                   {Count: 1, TotalNs: 2},
			key("relu"): {Count: 1, TotalNs: 1},
		},
	}}}
	req := Build(s, Options{})
	d := req.Dictionary
	var kp *profilespb.Profile
	for _, p := range req.ResourceProfiles[0].ScopeProfiles[0].Profiles {
		if d.StringTable[p.SampleType.TypeStrindex] == KernelTimeSampleType {
			kp = p
		}
	}
	if kp == nil {
		t.Fatal("no kernel_gpu_time profile")
	}
	got := map[string]int64{}
	for _, sm := range kp.Samples {
		var frames []string
		for _, li := range d.StackTable[sm.StackIndex].LocationIndices {
			frames = append(frames, d.StringTable[d.FunctionTable[d.LocationTable[li].Lines[0].FunctionIndex].NameStrindex])
		}
		got[strings.Join(frames, " < ")] = sm.Values[0]
	}
	want := map[string]int64{"gemm < cuda:0": 20, "relu < cuda:0": 1}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for k, v := range want {
		if got[k] != v {
			t.Fatalf("got %v, want %v", got, want)
		}
	}
}

// NVTX range times become their own profile type: stacks of NVTX ranges only.
func TestBuildNvtxTimes(t *testing.T) {
	start := time.Unix(1700000000, 0)
	s := &collect.Snapshot{Start: start, End: start.Add(time.Second), Processes: []collect.ProcessSnapshot{{
		Process: &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "argus"}}},
		NvtxSamples: map[collect.Key]collect.Stat{
			{Labels: "decode s3 f#"}:                                   {Count: 25, TotalNs: 4000},
			{Labels: "infer batch n=8" + collect.LabelSep + "enqueue"}: {Count: 3, TotalNs: 900},
		},
	}}}
	reqs := BuildRequests(s, Options{})
	if len(reqs) != 1 {
		t.Fatalf("got %d requests", len(reqs))
	}
	d := reqs[0].Dictionary
	profiles := reqs[0].ResourceProfiles[0].ScopeProfiles[0].Profiles
	if len(profiles) != 2 {
		t.Fatalf("want nvtx_time and nvtx_ranges, got %d profiles", len(profiles))
	}
	byType := map[string]map[string]int64{}
	for _, p := range profiles {
		typ := d.StringTable[p.PeriodType.TypeStrindex] + ":" + d.StringTable[p.SampleType.TypeStrindex]
		byType[typ] = map[string]int64{}
		for _, smp := range p.Samples {
			var frames []string
			for _, li := range d.StackTable[smp.StackIndex].LocationIndices {
				frames = append(frames, d.StringTable[d.FunctionTable[d.LocationTable[li].Lines[0].FunctionIndex].NameStrindex])
			}
			byType[typ][strings.Join(frames, "|")] = smp.Values[0]
		}
	}
	want := map[string]map[string]int64{
		"nvtx:nvtx_time":   {"decode s3 f#": 4000, "enqueue|infer batch n=8": 900},
		"nvtx:nvtx_ranges": {"decode s3 f#": 25, "enqueue|infer batch n=8": 3},
	}
	for typ, w := range want {
		for stack, v := range w {
			if byType[typ][stack] != v {
				t.Fatalf("%s %s = %d, want %d (all: %v)", typ, stack, byType[typ][stack], v, byType)
			}
		}
	}
}

// A span's NVTX range time sits under its own root in span_gpu_time.
func TestBuildSpanNvtxRoot(t *testing.T) {
	start := time.Unix(1700000000, 0)
	k := collect.Key{Device: collect.NvtxDevice, SpanID: [8]byte{1}, TraceID: [16]byte{1},
		Labels: "infer batch" + collect.LabelSep + "gather batch"}
	s := &collect.Snapshot{Start: start, End: start.Add(time.Second), Processes: []collect.ProcessSnapshot{{
		Process:     &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "argus"}}},
		SpanSamples: map[collect.Key]collect.Stat{k: {Count: 1, TotalNs: 13000}},
	}}}
	req := Build(s, Options{})
	d := req.Dictionary
	smp := req.ResourceProfiles[0].ScopeProfiles[0].Profiles[0].Samples[0]
	var frames []string
	for _, li := range d.StackTable[smp.StackIndex].LocationIndices {
		frames = append(frames, d.StringTable[d.FunctionTable[d.LocationTable[li].Lines[0].FunctionIndex].NameStrindex])
	}
	if got := strings.Join(frames, "|"); got != "gather batch|infer batch|"+SpanNvtxRoot {
		t.Fatalf("stack (leaf first) %q", got)
	}
}

// Chunk times stay inside the interval, also for a very short one.
func TestChunkTimesStayInInterval(t *testing.T) {
	start := time.Unix(1700000000, 0)
	n := 2*MaxSamplesPerProfile + 1
	samples := make(map[collect.Key]collect.Stat, n)
	for i := 0; i < n; i++ {
		samples[collect.Key{Name: "k", SpanID: [8]byte{byte(i), byte(i >> 8), 1}}] = collect.Stat{Count: 1, TotalNs: 1}
	}
	end := start.Add(time.Millisecond)
	s := &collect.Snapshot{Start: start, End: end, Processes: []collect.ProcessSnapshot{{
		Process: &collect.Process{PID: 1, Resource: []collect.Attr{{Key: "service.name", Value: "a"}}}, Samples: samples}}}
	for _, r := range BuildRequests(s, Options{}) {
		p := r.ResourceProfiles[0].ScopeProfiles[0].Profiles[0]
		if ts := int64(p.TimeUnixNano); ts < start.UnixNano() || ts >= end.UnixNano() || p.DurationNano > uint64(time.Millisecond) {
			t.Fatalf("chunk at %d, duration %d: outside [%d, %d)", ts, p.DurationNano, start.UnixNano(), end.UnixNano())
		}
	}
}
