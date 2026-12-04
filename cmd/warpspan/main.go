// Command warpspan is the node agent: it receives kernel records from every
// process running libwarpspan.so on this machine and exports them as OTLP
// profiles (gRPC) to an OpenTelemetry Collector or Pyroscope.
package main

import (
	"context"
	"crypto/subtle"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/RazinAI/warpspan/agent/collect"
	"github.com/RazinAI/warpspan/agent/group"
	"github.com/RazinAI/warpspan/agent/otlp"
	"github.com/RazinAI/warpspan/agent/record"
	"github.com/RazinAI/warpspan/agent/server"
	"github.com/RazinAI/warpspan/agent/timeline"
)

const version = "0.2.0"

// headerFlag parses key=value pairs (values percent-decoded, as in
// OTEL_EXPORTER_OTLP_HEADERS).
type headerFlag map[string]string

func (h headerFlag) String() string { return fmt.Sprint(map[string]string(h)) }

func (h headerFlag) Set(v string) error {
	for _, kv := range strings.Split(v, ",") {
		k, val, ok := strings.Cut(kv, "=")
		k = strings.TrimSpace(k)
		if !ok || k == "" {
			return fmt.Errorf("want key=value, got %q", kv)
		}
		dv, err := url.PathUnescape(strings.TrimSpace(val))
		if err != nil {
			return fmt.Errorf("header %q: %w", k, err)
		}
		h[k] = dv
	}
	return nil
}

func envOr(def string, names ...string) string {
	for _, n := range names {
		if v := os.Getenv(n); v != "" {
			return v
		}
	}
	return def
}

func main() {
	log := slog.New(slog.NewTextHandler(os.Stderr, nil))
	if len(os.Args) > 1 && os.Args[1] == "gateway" {
		os.Exit(runGateway(log, os.Args[2:]))
	}
	if len(os.Args) > 1 && os.Args[1] == "webhook" {
		os.Exit(runWebhook(log, os.Args[2:]))
	}
	if len(os.Args) > 1 && os.Args[1] == "record" {
		os.Exit(runRecord(os.Args[2:]))
	}

	headers := headerFlag{}
	if v := envOr("", "OTEL_EXPORTER_OTLP_PROFILES_HEADERS", "OTEL_EXPORTER_OTLP_HEADERS"); v != "" {
		if err := headers.Set(v); err != nil {
			log.Error("invalid OTEL_EXPORTER_OTLP_(PROFILES_)HEADERS", "err", err)
			os.Exit(2)
		}
	}
	socket := flag.String("socket", envOr("/var/run/warpspan/warpspan.sock", "WARPSPAN_SOCKET"),
		"unix socket the capture libraries connect to (env WARPSPAN_SOCKET)")
	endpoint := flag.String("otlp-endpoint", envOr("http://localhost:4317", "OTEL_EXPORTER_OTLP_PROFILES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT"),
		`OTLP/gRPC endpoint: http://host:port (plaintext), https://host:port or host:port (TLS); "none" disables export`)
	flag.Var(headers, "otlp-header", "gRPC metadata key=value, repeatable (env OTEL_EXPORTER_OTLP_HEADERS)")
	interval := flag.Duration("interval", 10*time.Second, "how often to export profiles")
	nodeName := flag.String("node-name", envOr("", "NODE_NAME"), "added as k8s.node.name to every profile (env NODE_NAME)")
	maxSamples := flag.Int("max-samples", collect.DefaultMaxKeysPerProcess,
		"most distinct samples (kernel x span x NVTX labels) per process per interval; past it, spans and labels are dropped")
	spanProfiles := flag.String("span-profiles", string(group.Grouped),
		"per-span GPU profiles: grouped (about one row per span: group profiles, each span's own total, full detail for the slowest), "+
			"full (every span keeps every kernel; cost grows with traffic), off")
	exemplars := flag.Int("exemplars", group.DefaultOptions().Exemplars,
		"grouped mode: slowest spans per process per interval that keep every kernel")
	tdef := timeline.DefaultOptions()
	tlDir := flag.String("timeline-dir", envOr("/var/lib/warpspan/timeline", "WARPSPAN_TIMELINE_DIR"),
		`where timeline windows (Perfetto traces) are kept; "" turns the timeline off (env WARPSPAN_TIMELINE_DIR)`)
	tlListen := flag.String("timeline-listen", "127.0.0.1:9099", "address of the timeline view and API Grafana embeds")
	tlUI := flag.String("timeline-ui", envOr("/usr/share/warpspan/perfetto-ui", "WARPSPAN_TIMELINE_UI"),
		"directory with the Perfetto UI (unzipped perfetto-ui.zip) the timeline view runs in (env WARPSPAN_TIMELINE_UI)")
	tlEvery := flag.Duration("timeline-every", tdef.Every, "how often a periodic timeline window is kept; 0: none")
	tlWindow := flag.Duration("timeline-window", tdef.Window, "length of a periodic timeline window")
	tlBuffer := flag.Duration("timeline-buffer", tdef.Buffer, "history kept per process to cut windows from")
	tlTriggers := flag.Bool("timeline-slowest", tdef.Triggers, "also keep a window around the slowest request (at most one per process every 10 s)")
	tlMaxBytes := flag.Int64("timeline-max-bytes", 1<<30, "disk space for timeline windows; the oldest are deleted past it")
	tlMaxAge := flag.Duration("timeline-max-age", 24*time.Hour, "timeline windows older than this are deleted")
	tlPush := flag.String("timeline-push", envOr("", "WARPSPAN_TIMELINE_GATEWAY"),
		"base URL of a timeline gateway (warpspan gateway) to upload windows to, e.g. http://warpspan-gateway:9099; "+
			"then the agent serves no view of its own unless --timeline-listen is given (env WARPSPAN_TIMELINE_GATEWAY)")
	tlToken := flag.String("timeline-push-token", envOr("", "WARPSPAN_TIMELINE_TOKEN"),
		"bearer token for uploads to the gateway (env WARPSPAN_TIMELINE_TOKEN)")
	spanStages := flag.Bool("span-cpu-stages", false,
		"also put each span's NVTX stages (thread time, root frame \"cpu (NVTX ranges)\") in its span_gpu_time profile; "+
			"the timeline shows them over time instead")
	recordMode := flag.String("record", envOr(string(record.Always), "WARPSPAN_RECORD"),
		"always: processes record all the time; triggered: they stay idle until a recording is started "+
			"(POST /api/record on the gateway or on --timeline-listen, or \"warpspan record\"). "+
			"Set WARPSPAN_RECORD=triggered on the GPU processes too, so they start idle (env WARPSPAN_RECORD)")
	showVersion := flag.Bool("version", false, "print version and exit")
	flag.Parse()

	if *showVersion {
		fmt.Println("warpspan", version)
		return
	}

	var extra []collect.Attr
	if *nodeName != "" {
		extra = append(extra, collect.Attr{Key: "k8s.node.name", Value: *nodeName})
	}
	coll := collect.New(extra)
	coll.SetMaxSamples(*maxSamples)
	mode, err := group.ParseMode(*spanProfiles)
	if err != nil {
		log.Error("invalid --span-profiles", "err", err)
		os.Exit(2)
	}
	rmode, err := record.ParseMode(*recordMode)
	if err != nil {
		log.Error("invalid --record", "err", err)
		os.Exit(2)
	}
	gopts := group.DefaultOptions()
	gopts.Mode, gopts.Exemplars = mode, max(*exemplars, 0)
	grouper := group.New(gopts)

	var exporter *otlp.Exporter
	if *endpoint != "none" {
		if exporter, err = otlp.NewExporter(*endpoint, headers); err != nil {
			log.Error("invalid OTLP endpoint", "err", err)
			os.Exit(2)
		}
		defer exporter.Close()
	}

	l, err := server.Listen(*socket)
	if err != nil {
		log.Error("cannot listen", "socket", *socket, "err", err)
		os.Exit(1)
	}
	log.Info("warpspan agent started", "version", version, "socket", *socket, "otlp_endpoint", *endpoint, "interval", *interval,
		"span_profiles", mode, "exemplars", gopts.Exemplars, "record", rmode)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	ctrl := record.New(rmode, log)
	go ctrl.Run(ctx)
	if rmode == record.Triggered && *tlPush != "" {
		go record.Poll(ctx, ctrl, *tlPush, *tlToken, 2*time.Second, log)
	}
	srv := &server.Server{Collector: coll, Log: log, SpanStages: *spanStages, Record: ctrl}
	var rec *timeline.Recorder
	var pusher *timeline.Pusher
	if *tlDir != "" {
		topts := tdef
		topts.Every, topts.Window, topts.Buffer, topts.Triggers = *tlEvery, max(*tlWindow, 10*time.Millisecond), *tlBuffer, *tlTriggers
		node := *nodeName
		if node == "" { // window file names must be unique at a gateway
			node, _ = os.Hostname()
		}
		store := &timeline.Store{Dir: *tlDir, MaxBytes: *tlMaxBytes, MaxAge: *tlMaxAge, Node: node}
		listenSet := false
		flag.Visit(func(f *flag.Flag) { listenSet = listenSet || f.Name == "timeline-listen" })
		if *tlPush != "" {
			pusher = timeline.NewPusher(store, *tlPush, *tlToken, log)
			store.OnWrite = pusher.Push
			if !listenSet {
				*tlListen = ""
			}
		}
		if err := os.MkdirAll(*tlDir, 0o755); err != nil {
			log.Warn("timeline off: cannot create --timeline-dir", "dir", *tlDir, "err", err)
		} else {
			rec = timeline.New(topts, store)
			srv.Timeline = rec
			ui := *tlUI
			if _, err := os.Stat(filepath.Join(ui, "index.html")); err != nil && *tlListen != "" {
				log.Warn("no Perfetto UI in --timeline-ui; windows are kept but the view can't show them", "dir", ui)
				ui = ""
			}
			if *tlListen != "" {
				// Recordings can be started here without a token only on a
				// loopback address (and never by a web page: those send Origin).
				// On any other address it needs --timeline-push-token.
				host, _, _ := net.SplitHostPort(*tlListen)
				ip := net.ParseIP(host)
				loopback := host == "localhost" || (ip != nil && ip.IsLoopback())
				local := func(w http.ResponseWriter, r *http.Request, write bool) bool {
					ok := !write || (r.Header.Get("Origin") == "" && (loopback ||
						(*tlToken != "" && subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+*tlToken)) == 1)))
					if !ok {
						http.Error(w, "starting a recording here needs a loopback --timeline-listen or the --timeline-push-token", http.StatusForbidden)
					}
					return ok
				}
				hs := &http.Server{Addr: *tlListen,
					Handler:           timeline.Handler(store, ui, timeline.HandlerOptions{Record: ctrl.Handler(local)}),
					ReadHeaderTimeout: 10 * time.Second}
				go func() {
					if err := hs.ListenAndServe(); err != nil && err != http.ErrServerClosed {
						log.Error("timeline view failed", "addr", *tlListen, "err", err)
					}
				}()
				defer hs.Close()
			}
			go func() {
				t := time.NewTicker(time.Second)
				defer t.Stop()
				for {
					select {
					case <-ctx.Done():
						return
					case <-t.C:
						for _, err := range rec.Tick() {
							log.Warn("timeline window not written", "err", err)
						}
					}
				}
			}()
			log.Info("timeline on", "dir", *tlDir, "listen", *tlListen, "gateway", *tlPush, "every", topts.Every,
				"window", topts.Window, "slowest", topts.Triggers)
		}
	}
	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.Serve(ctx, l) }()

	opts := otlp.Options{ScopeVersion: version}
	ticker := time.NewTicker(*interval)
	defer ticker.Stop()
	// Each flush must finish within its budget so a hung Collector neither
	// delays the next interval nor blocks shutdown past the k8s grace period.
	flushWithin := func(budget time.Duration, final bool) {
		fctx, cancel := context.WithTimeout(context.Background(), budget)
		defer cancel()
		flush(fctx, log, coll, grouper, exporter, opts, final)
	}
	for {
		select {
		case <-ticker.C:
			flushWithin(*interval, false)
		case err := <-serveErr:
			if err != nil {
				log.Error("server failed", "err", err)
			}
			flushWithin(shutdownFlushTimeout, true)
			return
		case <-ctx.Done():
			log.Info("shutting down")
			<-serveErr // wait for connections to drain
			flushWithin(shutdownFlushTimeout, true)
			if rec != nil {
				rec.Tick() // windows of processes that just closed
			}
			if pusher != nil {
				pusher.Close(10 * time.Second)
			}
			return
		}
	}
}

const shutdownFlushTimeout = 10 * time.Second

func flush(ctx context.Context, log *slog.Logger, c *collect.Collector, g *group.Grouper, exp *otlp.Exporter,
	opts otlp.Options, final bool) {
	raw := c.Snapshot(time.Now())
	snap, gstats := g.Apply(raw, final)
	if len(raw.Processes) == 0 && len(snap.Processes) == 0 {
		return
	}
	var kernels, linked, unlinkedByCap int64
	var dropped uint64
	var stagesDropped int64
	for _, p := range raw.Processes {
		for k, st := range p.Samples {
			if k.IsNvtx() { // a span's NVTX range time, not kernels
				continue
			}
			kernels += st.Count
			if k.Linked() {
				linked += st.Count
			}
		}
		dropped += p.Dropped
		unlinkedByCap += p.Unlinked
		stagesDropped += p.StagesDropped
	}
	var spanRows, serviceRows, nvtxRows int
	for _, p := range snap.Processes {
		spanRows += len(p.SpanSamples)
		serviceRows += len(p.Samples)
		nvtxRows += len(p.NvtxSamples)
	}
	log.Info("interval", "processes", len(raw.Processes), "kernels", kernels, "linked_to_spans", linked,
		"dropped", dropped, "unlinked_over_cap", unlinkedByCap, "spans", gstats.Spans, "span_groups", gstats.Groups,
		"exemplars", gstats.Exemplars, "spans_held", gstats.HeldBack, "service_rows", serviceRows, "span_rows", spanRows, "parent_rows", gstats.ParentRows, "nvtx_rows", nvtxRows, "stages_dropped", stagesDropped)
	if exp == nil {
		return
	}
	// At most otlp.MaxSamplesPerProfile samples per request keeps each one
	// well under gRPC's common 4 MiB receive limit.
	for _, req := range otlp.BuildRequests(snap, opts) {
		if err := exp.Export(ctx, req); err != nil {
			pid := ""
			for _, a := range req.ResourceProfiles[0].Resource.Attributes {
				if a.Key == "process.pid" {
					pid = a.Value.GetStringValue()
				}
			}
			log.Error("export failed; this part of the interval is dropped", "pid", pid, "err", err)
		}
	}
}

// runGateway is "warpspan gateway": the central timeline service. Agents
// upload their windows to it (--timeline-push); it keeps them and serves them
// to the Warpspan Grafana data source, and the viewer to the Warpspan panel.
func runGateway(log *slog.Logger, args []string) int {
	fs := flag.NewFlagSet("gateway", flag.ExitOnError)
	dir := fs.String("dir", envOr("/var/lib/warpspan/gateway", "WARPSPAN_GATEWAY_DIR"), "where windows are kept")
	listen := fs.String("listen", "0.0.0.0:9099", "address to serve on")
	ui := fs.String("ui", envOr("/usr/share/warpspan/perfetto-ui", "WARPSPAN_TIMELINE_UI"), "directory with the Perfetto UI")
	maxBytes := fs.Int64("max-bytes", 10<<30, "disk space for windows; the oldest are deleted past it")
	maxAge := fs.Duration("max-age", 7*24*time.Hour, "windows written longer ago than this are deleted")
	token := fs.String("upload-token", envOr("", "WARPSPAN_TIMELINE_TOKEN"),
		"if set, agents must send it as a bearer token to upload (env WARPSPAN_TIMELINE_TOKEN)")
	readToken := fs.String("read-token", envOr("", "WARPSPAN_GATEWAY_READ_TOKEN"),
		"if set, listing and fetching windows needs it as a bearer token, which Grafana's Warpspan data source adds "+
			"(env WARPSPAN_GATEWAY_READ_TOKEN); the viewer itself (/perfetto, /embed) stays open")
	origins := fs.String("frame-origins", envOr("", "WARPSPAN_GATEWAY_FRAME_ORIGINS"),
		"comma-separated Grafana origins (https://grafana.example.com) allowed to embed the timeline viewer; "+
			"empty: any (env WARPSPAN_GATEWAY_FRAME_ORIGINS)")
	fs.Parse(args)
	if *readToken != "" && (*token == "" || *token == *readToken) {
		// Grafana's data source proxy forwards POSTs too: with no upload token,
		// or the same one, anyone who can query the data source could upload.
		log.Error("--read-token needs a different --upload-token")
		return 2
	}
	var frameOrigins []string
	for _, o := range strings.Split(*origins, ",") {
		if o = strings.TrimSpace(o); o != "" {
			frameOrigins = append(frameOrigins, o)
		}
	}
	if err := os.MkdirAll(*dir, 0o755); err != nil {
		log.Error("cannot create --dir", "dir", *dir, "err", err)
		return 1
	}
	if _, err := os.Stat(filepath.Join(*ui, "index.html")); err != nil {
		log.Warn("no Perfetto UI in --ui; windows are kept but can't be viewed", "dir", *ui)
		*ui = ""
	}
	store := &timeline.Store{Dir: *dir, MaxBytes: *maxBytes, MaxAge: *maxAge}
	// Recordings started here (an alert's webhook) reach the agents that poll
	// this gateway. Starting one needs the upload token, never the read token:
	// Grafana's data source proxy adds that one to anybody's request.
	ctrl := record.New(record.Triggered, log)
	bearer := func(r *http.Request, tok string) bool {
		return subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+tok)) == 1
	}
	recordAllowed := func(w http.ResponseWriter, r *http.Request, write bool) bool {
		// X-Warpspan-Token: where Grafana's data source puts the upload token
		// for its Record button; its Authorization header carries the read token.
		ok := *token == "" || bearer(r, *token) ||
			subtle.ConstantTimeCompare([]byte(r.Header.Get("X-Warpspan-Token")), []byte(*token)) == 1
		if !write {
			ok = *readToken == "" || bearer(r, *readToken) || (*token != "" && bearer(r, *token))
		}
		if !ok {
			http.Error(w, "bad token", http.StatusUnauthorized)
		}
		return ok
	}
	hs := &http.Server{Addr: *listen,
		Handler: timeline.Handler(store, *ui, timeline.HandlerOptions{Uploads: true, UploadToken: *token,
			ReadToken: *readToken, FrameOrigins: frameOrigins, Record: ctrl.Handler(recordAllowed)}),
		ReadHeaderTimeout: 10 * time.Second, ReadTimeout: 2 * time.Minute, IdleTimeout: 2 * time.Minute}
	log.Info("warpspan gateway started", "version", version, "listen", *listen, "dir", *dir, "upload_token", *token != "",
		"read_token", *readToken != "", "frame_origins", frameOrigins)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 20*time.Second) // let uploads finish
		defer cancel()
		hs.Shutdown(sctx)
	}()
	if err := hs.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Error("gateway failed", "err", err)
		return 1
	}
	return 0
}

// runRecord is "warpspan record": starts (or stops) a recording on a gateway
// or on an agent's --timeline-listen address, for agents in --record=triggered.
func runRecord(args []string) int {
	fs := flag.NewFlagSet("record", flag.ExitOnError)
	target := fs.String("url", envOr("http://127.0.0.1:9099", "WARPSPAN_TIMELINE_GATEWAY"),
		"the gateway, or an agent's --timeline-listen address (env WARPSPAN_TIMELINE_GATEWAY)")
	token := fs.String("token", envOr("", "WARPSPAN_TIMELINE_TOKEN"), "the gateway's upload token (env WARPSPAN_TIMELINE_TOKEN)")
	dur := fs.Duration("for", record.DefaultFor, "how long to record (up to 1h)")
	service := fs.String("service", "", "only this service.name; empty: every service")
	stop := fs.Bool("stop", false, "stop the recording instead")
	status := fs.Bool("status", false, "only show the running recordings")
	fs.Parse(args)
	q := url.Values{}
	if *service != "" {
		q.Set("service", *service)
	}
	method := http.MethodPost
	switch {
	case *status:
		method = http.MethodGet
	case *stop:
		method = http.MethodDelete
	default:
		q.Set("for", dur.String())
	}
	req, err := http.NewRequest(method, strings.TrimRight(*target, "/")+"/api/record?"+q.Encode(), nil)
	if err != nil {
		fmt.Fprintln(os.Stderr, "warpspan record:", err)
		return 2
	}
	if *token != "" {
		req.Header.Set("Authorization", "Bearer "+*token)
	}
	resp, err := (&http.Client{Timeout: 10 * time.Second}).Do(req)
	if err != nil {
		fmt.Fprintln(os.Stderr, "warpspan record:", err)
		return 1
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusOK {
		fmt.Fprintf(os.Stderr, "warpspan record: %s: %s", resp.Status, body)
		return 1
	}
	os.Stdout.Write(body)
	return 0
}
