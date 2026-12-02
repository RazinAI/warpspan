package timeline

import (
	"bytes"
	"crypto/subtle"
	"encoding/json"
	"html/template"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Handler serves stored windows and the timeline view:
//
//	/view?service=&from=&to=   the page Grafana embeds: windows in the range, one open in Perfetto
//	/api/windows?service=&from=&to=   windows as JSON (from/to in Unix ms)
//	/files/<name>.pftrace.gz   a window's trace (gzipped Perfetto protobuf)
//	/perfetto/                 the Perfetto UI (static files from uiDir)
//	POST /api/windows          (gateway only) an agent uploads a window: body = the gzipped trace,
//	                           header X-Warpspan-Window = its WindowInfo as JSON
func Handler(store *Store, uiDir string, opts HandlerOptions) http.Handler {
	mux := http.NewServeMux()
	uploads := make(chan struct{}, 4) // at most 4 uploads buffered at once (64 MiB each)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("ok\n")) })
	mux.HandleFunc("/api/windows", func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodPost:
			uploads <- struct{}{}
			defer func() { <-uploads }()
			upload(store, opts, w, r)
			return
		case http.MethodGet, http.MethodHead:
		default:
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		if !readAllowed(opts, w, r) {
			return
		}
		service, from, to := query(r)
		list, err := store.List(service, from, to)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		limit := 500 // newest first; a long time range over many processes has thousands
		if v, err := strconv.Atoi(r.URL.Query().Get("limit")); err == nil && v > 0 {
			limit = min(v, 5000)
		}
		if len(list) > limit {
			list = list[:limit]
		}
		if list == nil {
			list = []WindowInfo{}
		}
		json.NewEncoder(w).Encode(list)
	})
	mux.HandleFunc("/files/", func(w http.ResponseWriter, r *http.Request) {
		if !readAllowed(opts, w, r) {
			return
		}
		path := store.Path(r.URL.Path[len("/files/"):])
		if path == "" {
			http.NotFound(w, r)
			return
		}
		f, err := os.Open(path)
		if err != nil {
			http.NotFound(w, r)
			return
		}
		defer f.Close()
		st, _ := f.Stat()
		w.Header().Set("Content-Type", "application/octet-stream")
		http.ServeContent(w, r, st.Name(), st.ModTime(), f)
	})
	if uiDir != "" {
		files := http.StripPrefix("/perfetto/", http.FileServer(http.Dir(uiDir)))
		mux.HandleFunc("/perfetto/", func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/perfetto/" && r.URL.Path != "/perfetto/index.html" {
				files.ServeHTTP(w, r)
				return
			}
			page, err := os.ReadFile(filepath.Join(uiDir, "index.html"))
			if err != nil {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.Header().Set("Cache-Control", "no-cache")
			w.Write(bytes.Replace(page, []byte("<head>"), []byte("<head>"+quietResize), 1))
		})
		// The page Grafana's Warpspan panel frames: the viewer, with no data.
		// The panel fetches windows through Grafana and posts them here.
		mux.HandleFunc("/embed", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			if len(opts.FrameOrigins) > 0 { // only these Grafanas may frame the viewer and post to it
				w.Header().Set("Content-Security-Policy", "frame-ancestors "+strings.Join(opts.FrameOrigins, " "))
			}
			origins, _ := json.Marshal(opts.FrameOrigins)
			w.Write([]byte(strings.Replace(embedPage, "__ORIGINS__", string(origins), 1)))
		})
	}
	mux.HandleFunc("/view", func(w http.ResponseWriter, r *http.Request) {
		service, from, to := query(r)
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		if opts.Uploads { // a gateway: the view is the Grafana panel
			http.Error(w, "use the Warpspan timeline panel in Grafana", http.StatusNotFound)
			return
		}
		viewPage.Execute(w, map[string]any{"Service": service, "From": from.UnixMilli(), "To": to.UnixMilli(),
			"HasUI": uiDir != ""})
	})
	if opts.Record != nil {
		mux.Handle("/api/record", opts.Record)
	}
	return mux
}

// HandlerOptions configure Handler.
type HandlerOptions struct {
	Uploads     bool   // accept windows from agents (the gateway)
	UploadToken string // if set, uploads need "Authorization: Bearer <token>"
	// ReadToken, if set, is needed to list and fetch windows
	// ("Authorization: Bearer <token>", which Grafana's Warpspan data source
	// adds). The viewer (/perfetto, /embed) holds no data and stays open.
	ReadToken string
	// FrameOrigins, if set, are the Grafana origins (https://grafana.example)
	// allowed to frame /embed and post traces to it.
	FrameOrigins []string
	// Record, if set, serves /api/record (starting and stopping recordings).
	Record http.Handler
}

func readAllowed(opts HandlerOptions, w http.ResponseWriter, r *http.Request) bool {
	if opts.ReadToken == "" ||
		subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+opts.ReadToken)) == 1 {
		return true
	}
	http.Error(w, "bad read token", http.StatusUnauthorized)
	return false
}

// quietResize goes first into the Perfetto UI's page. Browsers report
// "ResizeObserver loop completed with undelivered notifications" as an error
// when a resize handler resizes something again, which happens when the panel
// around the viewer changes size; nothing is lost, the notification comes one
// frame later. Perfetto shows every error as a crash dialog, so this one is
// stopped before Perfetto's own handlers see it.
const quietResize = `<script>window.addEventListener('error', function (e) {
  if (/^ResizeObserver loop/.test(e.message || '')) { e.stopImmediatePropagation(); e.preventDefault(); }
}, true);</script>`

// embedPage is framed by the Warpspan panel in Grafana. The panel posts
// {warpspan: {buffer, title, dark}}; the page hands the trace to the Perfetto
// UI it frames (same origin, so Perfetto trusts it without asking).
const embedPage = `<!doctype html>
<html><head><meta charset="utf-8"><title>Warpspan timeline</title>
<style>html,body{margin:0;height:100%;background:#111217}iframe{border:0;width:100%;height:100%}</style></head>
<body><iframe id="ui"></iframe><script>
const ui = document.getElementById('ui');
const allowed = __ORIGINS__; // empty: any parent
let ready = null, pending = null, parentReady = false;
function settings(dark) {
  try {
    const st = JSON.parse(localStorage.getItem('perfettoSettings') || '{}');
    st.theme = dark ? 'dark' : 'light';
    st.timestampFormat = 'traceTz';
    localStorage.setItem('perfettoSettings', JSON.stringify(st));
  } catch (e) {}
}
function start(dark) {
  if (ready) return ready;
  settings(dark);
  const startup = [{id: 'dev.perfetto.ExpandTracksByRegex', args: ['.*\\(pid [0-9]+\\)|Requests|NVTX ranges|GPU|cuda:.*']}];
  ui.src = 'perfetto/#!/?mode=embedded&hideSidebar=true&startupCommands=' + encodeURIComponent(JSON.stringify(startup));
  ready = new Promise(resolve => {
    const ping = setInterval(() => ui.contentWindow && ui.contentWindow.postMessage('PING', window.origin), 100);
    window.addEventListener('message', e => {
      if (e.source === ui.contentWindow && e.data === 'PONG') { clearInterval(ping); resolve(); }
    });
  });
  return ready;
}
window.addEventListener('message', async e => {
  if (e.source !== window.parent) return;
  if (allowed.length && !allowed.includes(e.origin)) return;
  if (e.data === 'PING') { e.source.postMessage('PONG', '*'); return; }
  const m = e.data && e.data.warpspan;
  if (!m || !(m.buffer instanceof ArrayBuffer)) return;
  await start(m.dark !== false);
  const prev = ui.contentWindow.app && ui.contentWindow.app.trace;
  ui.contentWindow.postMessage({perfetto: {buffer: m.buffer, title: String(m.title || ''), keepApiOpen: true}}, window.origin, [m.buffer]);
  const f = m.focus;
  if (f && isFinite(f.startMs) && isFinite(f.durMs)) focus(f, prev, ++focusSeq);
});
// Marks a time span (a request the user came from) in the loaded trace and
// zooms to it. Perfetto is same-origin, so its app object is reachable.
let focusSeq = 0;
async function focus(f, prev, seq) {
  let t = null;
  for (let i = 0; i < 300 && !t; i++) { // the trace takes a moment to load
    await new Promise(r => setTimeout(r, 100));
    if (seq !== focusSeq) return; // another window was opened meanwhile
    const cur = ui.contentWindow.app && ui.contentWindow.app.trace;
    if (cur && cur !== prev && cur.traceInfo) t = cur;
  }
  if (!t) return;
  await new Promise(r => setTimeout(r, 300));
  try {
    const info = t.traceInfo;
    let s = BigInt(Math.round(f.startMs * 1e6)) + info.unixOffset;
    let e = s + BigInt(Math.max(1, Math.round(f.durMs * 1e6)));
    if (s < info.start) s = info.start;
    if (e > info.end) e = info.end;
    if (e <= s) return;
    t.notes.addSpanNote({start: s, end: e, text: String(f.label || '').slice(0, 80), color: '#ff9830'});
    t.timeline.panSpanIntoView(s, e, {align: 'zoom', margin: 0.15});
  } catch (err) { console.warn('warpspan: could not mark the request', err); }
}
</script></body></html>`

// MaxUpload bounds one uploaded window.
const MaxUpload = 64 << 20

func upload(store *Store, opts HandlerOptions, w http.ResponseWriter, r *http.Request) {
	if !opts.Uploads {
		http.Error(w, "uploads are off (not a gateway)", http.StatusMethodNotAllowed)
		return
	}
	if opts.UploadToken != "" && subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+opts.UploadToken)) != 1 {
		http.Error(w, "bad upload token", http.StatusUnauthorized)
		return
	}
	var info WindowInfo
	if err := json.Unmarshal([]byte(r.Header.Get("X-Warpspan-Window")), &info); err != nil {
		http.Error(w, "bad X-Warpspan-Window: "+err.Error(), http.StatusBadRequest)
		return
	}
	if err := info.validate(time.Now()); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if r.ContentLength > MaxUpload {
		http.Error(w, "window larger than 64 MiB", http.StatusRequestEntityTooLarge)
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, MaxUpload+1))
	if err != nil || len(body) > MaxUpload || len(body) < 2 || body[0] != 0x1f || body[1] != 0x8b {
		http.Error(w, "body must be a gzipped trace of at most 64 MiB", http.StatusBadRequest)
		return
	}
	if err := store.Put(info, body); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func query(r *http.Request) (service string, from, to time.Time) {
	q := r.URL.Query()
	service = q.Get("service")
	to = time.Now()
	from = to.Add(-time.Hour)
	if v, err := strconv.ParseInt(q.Get("from"), 10, 64); err == nil {
		from = time.UnixMilli(v)
	}
	if v, err := strconv.ParseInt(q.Get("to"), 10, 64); err == nil {
		to = time.UnixMilli(v)
	}
	return service, from, to
}

var viewPage = template.Must(template.New("view").Parse(`<!doctype html>
<html><head><meta charset="utf-8"><title>Warpspan timeline</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #111217; color: #ccccdc; font: 12px Inter, system-ui, sans-serif;
         display: flex; flex-direction: column; height: 100vh; }
  #bar { display: flex; gap: 6px; align-items: center; padding: 6px 8px; overflow-x: auto; white-space: nowrap;
         border-bottom: 1px solid #2c3235; }
  #bar b { margin-right: 4px; }
  button { background: #22252b; color: #ccccdc; border: 1px solid #34383e; border-radius: 4px; padding: 3px 8px;
           cursor: pointer; font: inherit; }
  button.on { border-color: #6e9fff; color: #fff; }
  button .slow { color: #ff9830; }
  #msg { padding: 24px; }
  iframe { flex: 1; border: 0; width: 100%; }
</style></head>
<body>
<div id="bar"><b>Timeline windows</b><span id="list">loading…</span></div>
<div id="msg" hidden></div>
<iframe id="ui" hidden></iframe>
<script>
const service = {{.Service}}, from = {{.From}}, to = {{.To}}, hasUI = {{.HasUI}};
const list = document.getElementById('list'), msg = document.getElementById('msg'), ui = document.getElementById('ui');
let ready = null, current = null;

function show(text) { msg.hidden = false; msg.textContent = text; ui.hidden = true; }

// Perfetto answers PING with PONG once it can take a trace.
function uiReady() {
  if (ready) return ready;
  // Perfetto keeps its settings in this origin's localStorage: dark theme and
  // wall-clock times in the agent's time zone, like Grafana.
  try {
    const st = JSON.parse(localStorage.getItem('perfettoSettings') || '{}');
    st.theme = 'dark';
    st.timestampFormat = 'traceTz';
    localStorage.setItem('perfettoSettings', JSON.stringify(st));
  } catch (e) {}
  ready = new Promise(resolve => {
    // Open with the process, its groups and the top-level NVTX labels
    // expanded, in the dark theme Grafana uses.
    const startup = [
      {id: 'dev.perfetto.ExpandTracksByRegex', args: ['.*\\(pid [0-9]+\\)|Requests|NVTX ranges|GPU|cuda:.*']},
    ];
    ui.src = 'perfetto/#!/?mode=embedded&hideSidebar=true&startupCommands=' +
             encodeURIComponent(JSON.stringify(startup));
    ui.hidden = false;
    const ping = setInterval(() => ui.contentWindow && ui.contentWindow.postMessage('PING', window.origin), 100);
    window.addEventListener('message', e => {
      if (e.source === ui.contentWindow && e.data === 'PONG') { clearInterval(ping); resolve(); }
    });
  });
  return ready;
}

async function open(win, button) {
  document.querySelectorAll('#list button').forEach(b => b.classList.remove('on'));
  button.classList.add('on');
  current = win;
  const buf = await (await fetch('files/' + encodeURIComponent(win.file))).arrayBuffer();
  await uiReady();
  msg.hidden = true;
  ui.contentWindow.postMessage({perfetto: {buffer: buf, title: win.service + ' ' + win.start, keepApiOpen: true}},
                               window.origin);
}

function label(w) {
  const t = new Date(w.start).toLocaleTimeString([], {hour12: false});
  const ms = (new Date(w.end) - new Date(w.start)) + ' ms';
  const cut = w.cut ? ' (cut)' : '';
  return (w.reason === 'slowest' ? '<span class="slow">slowest request</span> ' : '') + t + ' · ' + ms + cut;
}

(async () => {
  if (!hasUI) { show('The agent was started without --timeline-ui: no viewer to show windows in.'); list.textContent = ''; return; }
  const q = new URLSearchParams({service, from, to});
  let wins = [];
  try { wins = await (await fetch('api/windows?' + q)).json(); } catch (e) { show('Cannot reach the Warpspan agent: ' + e); return; }
  list.textContent = '';
  if (!wins.length) {
    show('No timeline windows for ' + (service || 'any service') + ' in this time range. Windows are taken every minute and around the slowest request; widen the time range or wait a minute.');
    return;
  }
  wins.forEach(w => {
    const b = document.createElement('button');
    b.innerHTML = label(w);
    b.title = w.trace_id ? 'trace ' + w.trace_id : '';
    b.onclick = () => open(w, b);
    list.appendChild(b);
  });
  // Open the slowest-request window if there is one, else the newest.
  const first = wins.findIndex(w => w.reason === 'slowest');
  list.children[first >= 0 ? first : 0].click();
})();
</script></body></html>`))
