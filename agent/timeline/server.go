package timeline

import (
	"encoding/json"
	"html/template"
	"net/http"
	"os"
	"strconv"
	"time"
)

// Handler serves stored windows and the timeline view:
//
//	/view?service=&from=&to=   the page Grafana embeds: windows in the range, one open in Perfetto
//	/api/windows?service=&from=&to=   windows as JSON (from/to in Unix ms)
//	/files/<name>.pftrace.gz   a window's trace (gzipped Perfetto protobuf)
//	/perfetto/                 the Perfetto UI (static files from uiDir)
func Handler(store *Store, uiDir string) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/windows", func(w http.ResponseWriter, r *http.Request) {
		service, from, to := query(r)
		list, err := store.List(service, from, to)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if list == nil {
			list = []WindowInfo{}
		}
		json.NewEncoder(w).Encode(list)
	})
	mux.HandleFunc("/files/", func(w http.ResponseWriter, r *http.Request) {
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
		mux.Handle("/perfetto/", http.StripPrefix("/perfetto/", http.FileServer(http.Dir(uiDir))))
	}
	mux.HandleFunc("/view", func(w http.ResponseWriter, r *http.Request) {
		service, from, to := query(r)
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		viewPage.Execute(w, map[string]any{"Service": service, "From": from.UnixMilli(), "To": to.UnixMilli(),
			"HasUI": uiDir != ""})
	})
	return mux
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
    ui.src = 'perfetto/index.html#!/?mode=embedded&hideSidebar=true&startupCommands=' +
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
