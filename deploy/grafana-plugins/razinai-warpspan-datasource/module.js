// Warpspan data source: lists timeline windows from a Warpspan gateway (or an
// agent's own view) through Grafana's data source proxy, so Grafana's login
// and permissions apply and the browser never talks to the gateway directly.
// Plain AMD module; Grafana provides the imported libraries.
define(['@grafana/data', '@grafana/runtime', '@grafana/ui', 'react'], function (data, runtime, ui, React) {
  'use strict';
  var h = React.createElement;

  class WarpspanDataSource extends data.DataSourceApi {
    constructor(settings) {
      super(settings);
      this.base = settings.url; // /api/datasources/proxy/uid/<uid>
      // Where the browser loads the viewer from (the gateway's /embed page;
      // code only, no data). Windows themselves come through the proxy.
      var v = ((settings.jsonData && settings.jsonData.viewerUrl) || 'http://localhost:9099').replace(/\/+$/, '');
      try {
        var u = new URL(v);
        this.viewer = u.protocol === 'http:' || u.protocol === 'https:' ? v : '';
      } catch (e) {
        this.viewer = ''; // the panel says the Viewer URL is invalid
      }
    }

    windows(service, from, to, limit) {
      var q = new URLSearchParams({ service: service || '', from: String(from), to: String(to), limit: String(limit || 500) });
      return runtime.getBackendSrv().get(this.base + '/api/windows?' + q.toString());
    }

    // The running recordings: { mode, active: [{ service, remaining_ms }] }.
    recording() {
      return runtime.getBackendSrv().get(this.base + '/api/record', undefined, undefined, { showErrorAlert: false });
    }

    // Starts (or extends) a recording of service ('' for every service). Goes
    // through this plugin's api/record route: Grafana lets only Editors and
    // Admins use it and adds the Recording token there.
    record(service, minutes) {
      var q = new URLSearchParams({ for: String(Math.round(minutes * 60)) });
      if (service) q.set('service', service);
      return runtime.getBackendSrv().post(this.base + '/api/record?' + q.toString(), undefined, { showErrorAlert: false });
    }

    async query(options) {
      var self = this;
      var from = options.range.from.valueOf(), to = options.range.to.valueOf();
      // Arriving from a trace (dashboard variables at and dur, in ms): the
      // windows around that request, whatever the dashboard's time range.
      // The dashboard's query names both variables (at, dur) so that Grafana
      // asks again when they change.
      var tpl = runtime.getTemplateSrv();
      var at = parseFloat(tpl.replace('${at}', options.scopedVars)), dur = parseFloat(tpl.replace('${dur}', options.scopedVars));
      var near = null;
      if (isFinite(at) && at > 0)
        near = [Math.floor(at) - 120000, Math.ceil(at + (isFinite(dur) && dur > 0 ? dur : 0)) + 120000];
      var frames = await Promise.all(options.targets.filter(function (t) { return !t.hide; }).map(async function (t) {
        var service = runtime.getTemplateSrv().replace(t.service || '', options.scopedVars);
        // A target with a reason (the "Slowest requests" table) lists the
        // windows kept for that reason over the dashboard's own time range.
        var list = (await (near && !t.reason ? self.windows(service, near[0], near[1]) : self.windows(service, from, to))) || [];
        if (t.reason) list = list.filter(function (w) { return w.reason === t.reason; });
        return data.createDataFrame({
          refId: t.refId,
          name: 'windows',
          meta: { custom: { base: self.base, viewer: self.viewer } }, // traces come from base, the viewer from viewer
          fields: [
            { name: 'start', type: data.FieldType.time, values: list.map(function (w) { return Date.parse(w.start); }) },
            { name: 'end', type: data.FieldType.time, values: list.map(function (w) { return Date.parse(w.end); }) },
            { name: 'duration', type: data.FieldType.number, config: { unit: 'ms' },
              values: list.map(function (w) { return Date.parse(w.end) - Date.parse(w.start); }) },
            { name: 'reason', type: data.FieldType.string, values: list.map(function (w) { return w.reason; }) },
            { name: 'cut', type: data.FieldType.boolean, values: list.map(function (w) { return !!w.cut; }) },
            { name: 'service', type: data.FieldType.string, values: list.map(function (w) { return w.service; }) },
            { name: 'node', type: data.FieldType.string, values: list.map(function (w) { return w.node || ''; }) },
            { name: 'pid', type: data.FieldType.number, values: list.map(function (w) { return w.pid; }) },
            { name: 'trace_id', type: data.FieldType.string, values: list.map(function (w) { return w.trace_id || ''; }) },
            { name: 'file', type: data.FieldType.string, values: list.map(function (w) { return w.file; }) },
            { name: 'bytes', type: data.FieldType.number, values: list.map(function (w) { return w.bytes; }) },
          ],
        });
      }));
      return { data: frames };
    }

    // Variable query: the services that have windows in the time range.
    async metricFindQuery(query, options) {
      var range = (options && options.range) || runtime.getTemplateSrv().timeRange;
      var to = range ? range.to.valueOf() : Date.now(), from = range ? range.from.valueOf() : to - 864e5;
      var list = (await this.windows('', from, to)) || [];
      var seen = {};
      list.forEach(function (w) { seen[w.service] = true; });
      return Object.keys(seen).sort().map(function (s) { return { text: s }; });
    }

    async testDatasource() {
      try {
        var list = await this.windows('', Date.now() - 864e5, Date.now(), 5000);
        if (!this.viewer) return { status: 'error', message: 'Connected, but the Viewer URL must be an http(s) URL.' };
        return { status: 'success', message: 'Connected: ' + list.length + ' timeline windows in the last 24 hours.' };
      } catch (e) {
        return { status: 'error', message: 'Cannot reach the Warpspan gateway: ' + ((e && e.statusText) || e) };
      }
    }
  }

  function QueryEditor(props) {
    var q = props.query;
    return h(ui.InlineField, { label: 'Service', tooltip: 'service.name of the GPU process; variables like $service work' },
      h(ui.Input, {
        width: 30, value: q.service || '', placeholder: '$service',
        onChange: function (e) { props.onChange(Object.assign({}, q, { service: e.currentTarget.value })); },
        onBlur: props.onRunQuery,
      }));
  }

  function ConfigEditor(props) {
    var o = props.options, j = o.jsonData || {};
    var set = (o.secureJsonFields && o.secureJsonFields.recordToken) || false;
    return h('div', null,
      h(ui.DataSourceHttpSettings, {
        defaultUrl: 'http://warpspan-gateway:9099',
        dataSourceConfig: o,
        onChange: props.onOptionsChange,
        showAccessOptions: false,
      }),
      h('h3', { className: 'page-heading' }, 'Viewer'),
      h(ui.InlineField, {
        label: 'Viewer URL', labelWidth: 20,
        tooltip: 'The gateway as your users\' browsers reach it, for the timeline viewer (its /embed page). It serves code only; windows always come through Grafana.',
      }, h(ui.Input, {
        width: 40, value: j.viewerUrl || '', placeholder: 'http://localhost:9099',
        onChange: function (e) {
          props.onOptionsChange(Object.assign({}, o, { jsonData: Object.assign({}, j, { viewerUrl: e.currentTarget.value }) }));
        },
      })),
      h('h3', { className: 'page-heading' }, 'Recording'),
      h(ui.InlineField, {
        label: 'Recording token', labelWidth: 20,
        tooltip: 'The gateway\'s upload token, for the panel\'s Record button (agents with --record=triggered). Only Editors and Admins can use the button; the token stays in Grafana. Leave empty if the gateway has no tokens.',
      }, h(ui.SecretInput, {
        width: 40, isConfigured: set, value: (o.secureJsonData && o.secureJsonData.recordToken) || '',
        onReset: function () {
          props.onOptionsChange(Object.assign({}, o, {
            secureJsonFields: Object.assign({}, o.secureJsonFields, { recordToken: false }),
            secureJsonData: Object.assign({}, o.secureJsonData, { recordToken: '' }),
          }));
        },
        onChange: function (e) {
          props.onOptionsChange(Object.assign({}, o, { secureJsonData: Object.assign({}, o.secureJsonData, { recordToken: e.currentTarget.value }) }));
        },
      })));
  }

  return {
    plugin: new data.DataSourcePlugin(WarpspanDataSource).setConfigEditor(ConfigEditor).setQueryEditor(QueryEditor),
  };
});
