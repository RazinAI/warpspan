// Warpspan timeline panel: the windows the Warpspan data source returns for
// the dashboard's time range, one at a time in an embedded Perfetto viewer.
// The windows are fetched through the data source's proxy, so Grafana's login
// and permissions apply; the viewer (Perfetto, code only) is framed from the
// gateway's /embed page, which takes the trace by postMessage. Both URLs come
// from the Warpspan data source's own settings, never from query data.
// Plain AMD module; Grafana provides the imported libraries.
define(['@grafana/data', '@grafana/runtime', 'react'], function (data, runtime, React) {
  'use strict';
  var h = React.createElement;
  var DS_TYPE = 'razinai-warpspan-datasource';
  var MAX_BUTTONS = 100;

  function col(frame, name) {
    var f = frame && frame.fields.find(function (x) { return x.name === name; });
    return f ? Array.from(f.values) : [];
  }

  function windowsOf(frame) {
    var start = col(frame, 'start'), end = col(frame, 'end'), reason = col(frame, 'reason'), cut = col(frame, 'cut'),
        file = col(frame, 'file'), trace = col(frame, 'trace_id'), node = col(frame, 'node'), service = col(frame, 'service');
    var out = [];
    for (var i = 0; i < start.length; i++)
      out.push({ start: start[i], end: end[i], reason: reason[i], cut: cut[i], file: file[i], trace: trace[i],
                 node: node[i], service: service[i] });
    return out;
  }

  function label(w, many) {
    var t = new Date(w.start).toLocaleTimeString([], { hour12: false });
    return (many && w.service ? w.service + ' ' : '') + (w.reason === 'slowest' ? 'slowest request ' : '') + t + ' · ' +
      (w.end - w.start) + ' ms' + (w.cut ? ' (cut)' : '');
  }

  // The data source behind this panel's query, if it is a Warpspan one.
  function useWarpspanSource(props) {
    var req = props.data.request;
    var ref = (req && req.targets && req.targets[0] && req.targets[0].datasource) || (req && req.datasource);
    var key = ref ? (ref.uid || String(ref)) : '';
    var st = React.useState({}), ds = st[0], setDs = st[1];
    React.useEffect(function () {
      var live = true;
      if (!ref) { setDs({}); return; }
      runtime.getDataSourceSrv().get(ref).then(function (inst) {
        if (!live) return;
        if (!inst || inst.type !== DS_TYPE || !inst.viewer || !inst.base) setDs({ wrong: true });
        else setDs({ base: inst.base, viewer: inst.viewer, inst: inst });
      }, function () { if (live) setDs({ wrong: true }); });
      return function () { live = false; };
    }, [key]);
    return ds;
  }

  function mmss(ms) {
    var s = Math.max(0, Math.ceil(ms / 1000));
    return Math.floor(s / 60) + ':' + ('0' + (s % 60)).slice(-2);
  }

  // The Record button, for agents running with --record=triggered: records
  // one service (the dashboard's, unless another is picked) for the minutes
  // typed in. Editors and Admins only (Grafana enforces that on the data
  // source's route); everyone sees a running recording. Hidden while the
  // gateway reports no service that follows recordings (agents in "always"
  // mode, or an older gateway).
  function RecordControl(p) {
    var inst = p.inst;
    var user = (runtime.config.bootData && runtime.config.bootData.user) || {};
    var can = user.orgRole === 'Editor' || user.orgRole === 'Admin'; // what the route checks
    var m = React.useState('5'), mins = m[0], setMins = m[1];
    var u = React.useState(null), got = u[0], setGot = u[1]; // { st, at }: the gateway's answer and when
    var c = React.useState(null), pick = c[0], setPick = c[1];
    var e = React.useState(''), err = e[0], setErr = e[1];
    var b = React.useState(false), busy = b[0], setBusy = b[1];
    var t = React.useState(0), setTick = t[1];

    function take(st) {
      setGot(function (old) {
        var busy = ((st && st.active) || []).length > 0;
        // 20 s after the last recording ends, its last window has been written.
        return { st: st || {}, at: Date.now(), hotUntil: busy ? Date.now() + 20000 : (old && old.hotUntil) || 0 };
      });
    }
    React.useEffect(function () {
      if (!inst || !inst.recording) return;
      var live = true;
      var failed = 0; // one missed answer doesn't hide the row
      function ask() {
        inst.recording().then(function (st) { failed = 0; if (live) take(st); },
          function () { if (live && ++failed >= 3) setGot(null); });
      }
      ask();
      var id = setInterval(ask, 5000);
      return function () { live = false; clearInterval(id); };
    }, [inst]);

    var services = (got && got.st.services) || [], active = (got && got.st.active) || [];
    var picked = pick !== null && (pick === '' || services.indexOf(pick) >= 0); // not one that has gone
    var service = picked ? pick : p.service && services.indexOf(p.service) >= 0 ? p.service : services.length ? services[0] : '';
    var until = 0, running = [];
    active.forEach(function (a) {
      var end = got.at + a.remaining_ms;
      if (end <= Date.now()) return;
      running.push((a.service || 'every service') + ', ' + mmss(end - Date.now()) + ' left');
      if (a.service === '' || a.service === service) until = Math.max(until, end);
    });
    var on = until > Date.now(), any = running.length > 0;
    React.useEffect(function () {
      if (!any) return;
      var id = setInterval(function () { setTick(function (x) { return x + 1; }); }, 1000);
      return function () { clearInterval(id); };
    }, [any]);
    // While something records, and until its last window is written, refresh
    // the dashboard every 5 s, so windows and profiles appear without a
    // click. Grafana has no supported call for this from a panel
    // (RefreshEvent and the refresh URL parameter do nothing on a loaded
    // dashboard, checked on 13.3), so this asks the dashboard's own time
    // range to refresh; where that isn't there, the Refresh button is needed.
    var hot = any || (got && Date.now() < got.hotUntil);
    React.useEffect(function () {
      if (!hot) return;
      var id = setInterval(function () {
        try {
          if (runtime.locationService.getSearchObject().refresh) return; // the dashboard refreshes itself
          var ctx = window.__grafanaSceneContext, range = ctx && ctx.state && ctx.state.$timeRange;
          if (range && typeof range.onRefresh === 'function') range.onRefresh();
        } catch (x) {}
      }, 5000);
      return function () { clearInterval(id); };
    }, [hot]);
    React.useEffect(function () { if (p.onRecording) p.onRecording(any); }, [any]);

    if (!got || got.st.mode !== 'triggered' || (!services.length && !any)) return null;
    var n = parseFloat(mins), ok = isFinite(n) && n >= 0.1 && n <= 60;
    function start() {
      setBusy(true); setErr('');
      inst.record(service, n).then(take, function (x) {
        var st = x && x.status, text = (x && x.data && x.data.message) || (x && x.statusText) || String(x);
        setErr(st === 403 ? 'Only Editors and Admins can record.'
          : st === 401 || /authentication/i.test(text) ? 'The gateway refused: set the Recording token in the Warpspan data source.'
          : 'Could not start: ' + text);
      }).then(function () { setBusy(false); });
    }
    var line = 'rgba(128,128,128,.4)';
    var box = { font: 'inherit', fontSize: 12, background: 'transparent', color: 'inherit',
                border: '1px solid ' + line, borderRadius: 4, padding: '2px 8px' };
    var dark = runtime.config.theme2 ? runtime.config.theme2.isDark : true;
    return h('div', { style: { display: 'flex', gap: 6, alignItems: 'center', padding: '0 4px 6px', fontSize: 12 } },
      can ? h('button', {
        disabled: busy || !ok, onClick: start,
        title: 'Records for the minutes on the right (up to 60), then stops by itself. Recording slows apps that launch many small kernels.',
        style: Object.assign({}, box, { cursor: busy || !ok ? 'default' : 'pointer', opacity: busy || !ok ? 0.5 : 1 }),
      }, on ? 'Record longer' : 'Record') : null,
      can ? h('select', {
        value: service, 'aria-label': 'Service to record',
        onChange: function (ev) { setPick(ev.target.value); },
        // Grafana's own styles stretch a select and hide its text; options need solid colours.
        style: Object.assign({}, box, { background: dark ? '#181b1f' : '#fff', color: dark ? '#ccccdc' : '#24292e',
                                        width: 'auto', flex: 'none', height: 'auto', lineHeight: 'normal', appearance: 'auto' }),
      }, services.map(function (x) { return h('option', { key: x, value: x }, x); })
        .concat([h('option', { key: '', value: '' }, 'every service')])) : null,
      can ? h('span', null, 'for') : null,
      can ? h('input', {
        type: 'number', min: 1, max: 60, step: 'any', value: mins, 'aria-label': 'Minutes to record',
        onChange: function (ev) { setMins(ev.target.value); },
        style: Object.assign({}, box, { width: 56, borderColor: ok ? line : '#ff5f5f' }),
      }) : null,
      can ? h('span', null, 'min') : null,
      any ? h('span', { style: { color: '#ff5f5f' } }, '● recording ' + running.join('; ')) : null,
      err ? h('span', { style: { color: '#ff5f5f' } }, err) : null);
  }

  function TimelinePanel(props) {
    var ds = useWarpspanSource(props);
    var tgt = props.data.request && props.data.request.targets && props.data.request.targets[0];
    var svc = tgt && tgt.service ? props.replaceVariables(tgt.service) : '';
    if (svc.indexOf('$') >= 0) svc = '';
    var frame = props.data.series[0];
    var all = windowsOf(frame);
    var wins = all.slice(0, MAX_BUTTONS); // newest first
    var many = new Set(wins.map(function (w) { return w.service; })).size > 1;
    var sel = React.useState(null), picked = sel[0], setPicked = sel[1];
    var rec = React.useState(false), recording = rec[0], setRecording = rec[1];
    var msg = React.useState(''), error = msg[0], setError = msg[1];
    var iframe = React.useRef(null), ready = React.useRef(null);
    var dark = runtime.config.theme2 ? runtime.config.theme2.isDark : true;
    var viewer = ds.viewer, base = ds.base;
    var origin = null;
    try { if (viewer) origin = new URL(viewer).origin; } catch (e) {}

    // Arriving from a trace (dashboard variables trace, at, dur): open the
    // window kept for that request, or the one covering its time, and mark
    // the request in it.
    function v(name) {
      var x = props.replaceVariables('${' + name + '}');
      return x && x.indexOf('$') < 0 ? x : '';
    }
    var trace = v('trace'), at = parseFloat(v('at')), dur = parseFloat(v('dur'));
    // Trace IDs can arrive without their leading zeros; windows carry all 32 digits.
    trace = /^[0-9a-f]{1,32}$/i.test(trace) ? ('0'.repeat(32) + trace.toLowerCase()).slice(-32) : '';
    if (!isFinite(at) || at <= 0) at = NaN;
    if (!isFinite(dur) || dur < 0) dur = 0;
    var target = null, exact = false;
    if (!isNaN(at) && wins.length) {
      target = wins.find(function (w) { return trace && w.trace === trace; });
      if (!target) {
        var covering = wins.filter(function (w) { return w.start <= at + dur && w.end >= at; });
        covering.sort(function (a, b) { return (a.end - a.start) - (b.end - b.start); });
        target = covering[0];
      }
      exact = !!target;
      if (!target) target = wins.slice().sort(function (a, b) {
        return Math.abs(a.start - at) - Math.abs(b.start - at);
      })[0];
    }
    var arrival = isNaN(at) ? '' : trace + '/' + at;
    var applied = React.useRef('');
    React.useEffect(function () {
      if (!arrival) { applied.current = ''; return; }
      if (target && applied.current !== arrival) { applied.current = arrival; setPicked(target.file); }
    }, [arrival, target && target.file]);

    // Keep the shown window while it's still in the list; pick the slowest
    // request (or the newest window) only when there's nothing to keep.
    var current = wins.find(function (w) { return w.file === picked; });
    if (target && applied.current !== arrival) current = target;
    if (!current && wins.length) current = wins.find(function (w) { return w.reason === 'slowest'; }) || wins[0];
    var focus = null;
    if (current && !isNaN(at) && current.start <= at + dur && current.end >= at)
      focus = { startMs: at, durMs: dur, label: 'request ' + trace.slice(0, 8) };
    var focusKey = focus ? arrival : '';
    var file = current && current.file;
    React.useEffect(function () { if (file && file !== picked) setPicked(file); }, [file]);

    // A new viewer frame needs a new handshake.
    React.useEffect(function () { ready.current = null; }, [viewer]);

    function viewerReady() {
      if (ready.current) return ready.current;
      var stop = function () {};
      var p = new Promise(function (resolve, reject) {
        var tries = 0;
        var ping = setInterval(function () {
          if (++tries > 150) { // 15 s
            done();
            reject(new Error('the viewer at ' + viewer + ' does not answer (is it reachable from this browser, and https if Grafana is?)'));
            return;
          }
          if (iframe.current && iframe.current.contentWindow) iframe.current.contentWindow.postMessage('PING', origin);
        }, 100);
        function onMsg(e) {
          if (iframe.current && e.source === iframe.current.contentWindow && e.origin === origin && e.data === 'PONG') {
            done();
            resolve();
          }
        }
        function done() { clearInterval(ping); window.removeEventListener('message', onMsg); }
        stop = done;
        window.addEventListener('message', onMsg);
      });
      p.cancel = stop;
      ready.current = p;
      p.catch(function () { if (ready.current === p) ready.current = null; });
      return p;
    }
    React.useEffect(function () { return function () { if (ready.current && ready.current.cancel) ready.current.cancel(); }; }, []);

    React.useEffect(function () {
      if (!base || !origin || !file) return;
      var cancelled = false;
      setError('');
      var obs = runtime.getBackendSrv().fetch({ url: base + '/files/' + encodeURIComponent(file), responseType: 'arraybuffer' });
      new Promise(function (resolve, reject) {
        var sub = obs.subscribe({ next: function (r) { resolve(r.data); }, error: reject });
        if (cancelled) sub.unsubscribe();
      }).then(function (buf) {
        return viewerReady().then(function () {
          if (cancelled) return;
          iframe.current.contentWindow.postMessage({ warpspan: { buffer: buf, title: file, dark: dark, focus: focus } }, origin, [buf]);
        });
      }).catch(function (e) {
        if (!cancelled) setError('Cannot show ' + file + ': ' + ((e && (e.message || e.statusText)) || e));
      });
      return function () { cancelled = true; };
    }, [base, origin, file, focusKey]);

    var note = null;
    if (ds.wrong) note = 'This panel needs the Warpspan data source (with a Viewer URL) as its query.';
    else if (props.data.error) note = 'The Warpspan data source failed: ' + (props.data.error.message || 'unknown error');
    else if (base && !origin) note = 'The data source’s Viewer URL must be an http(s) URL.';
    else if (base && !wins.length && recording) note = 'Recording. The first windows appear here in a few seconds.';
    else if (base && !wins.length) note = 'No timeline windows in this time range. Windows are kept every minute and around the slowest request while the app records; widen the time range or wait a minute.';

    var bar = h('div', { style: { display: 'flex', gap: 6, overflowX: 'auto', whiteSpace: 'nowrap', paddingBottom: 6 } },
      wins.map(function (w) {
        var on = current && w.file === current.file;
        return h('button', {
          key: w.file, title: (w.trace ? 'trace ' + w.trace : '') + (w.node ? ' on ' + w.node : ''),
          onClick: function () { setPicked(w.file); },
          style: { font: 'inherit', fontSize: 12, padding: '2px 8px', borderRadius: 4, cursor: 'pointer',
                   border: '1px solid ' + (on ? '#6e9fff' : 'rgba(128,128,128,.4)'), background: 'transparent',
                   color: w.reason === 'slowest' ? '#ff9830' : 'inherit' },
        }, label(w, many));
      }).concat(all.length > MAX_BUTTONS ? [h('span', { key: 'more', style: { opacity: 0.7 } },
        '+' + (all.length - MAX_BUTTONS) + ' older: narrow the time range')] : []));
    var showFrame = !!(origin && !note);
    var from = null;
    if (arrival) {
      var what = 'Request ' + (trace ? trace.slice(0, 8) + '… ' : '') + 'at ' + new Date(at).toLocaleTimeString([], { hour12: false }) + ': ';
      if (!wins.length) what += 'no window was kept around it.';
      else if (focus) what += 'marked in orange in the timeline below.';
      else if (exact) what += 'pick its window to see it marked.';
      else what += 'no window was kept for this moment (windows are kept every minute and around the slowest request); showing the nearest one.';
      from = h('div', { style: { padding: '2px 4px 6px', fontSize: 12, display: 'flex', gap: 8, alignItems: 'center' } },
        h('span', { style: { color: focus ? '#ff9830' : 'inherit' } }, what),
        h('button', {
          style: { font: 'inherit', background: 'transparent', color: 'inherit', border: '1px solid rgba(128,128,128,.4)', borderRadius: 4, cursor: 'pointer' },
          onClick: function () { runtime.locationService.partial({ 'var-trace': '', 'var-at': '', 'var-dur': '' }, true); },
        }, 'Show the dashboard\u2019s time range'));
    }
    return h('div', { style: { display: 'flex', flexDirection: 'column', width: props.width, height: props.height } },
      from,
      ds.inst ? h(RecordControl, { inst: ds.inst, service: svc, onRecording: setRecording }) : null,
      wins.length ? bar : null,
      note || error ? h('div', { style: { padding: '8px 4px', color: error ? '#ff5f5f' : 'inherit' } }, note || error) : null,
      // Always mounted once there's a viewer, so the handshake isn't lost when
      // the list is empty for a moment.
      origin ? h('iframe', {
        key: viewer, ref: iframe, title: 'Warpspan timeline', src: viewer + '/embed',
        style: { flex: 1, border: 0, width: '100%', display: showFrame ? 'block' : 'none' },
      }) : null);
  }

  return { plugin: new data.PanelPlugin(TimelinePanel) };
});
