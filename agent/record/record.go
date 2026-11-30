// Package record decides when capture libraries record. In "always" mode
// they always do. In "triggered" mode they stay idle (loaded, hooks off)
// until a recording is started for a while: by a POST to /api/record (an
// alert's webhook, or "warpspan record"), on this agent or on the gateway
// the agent polls.
package record

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Mode is the --record setting.
type Mode string

const (
	Always    Mode = "always"
	Triggered Mode = "triggered"
)

// ParseMode parses a --record value.
func ParseMode(s string) (Mode, error) {
	switch Mode(s) {
	case Always, Triggered:
		return Mode(s), nil
	}
	return "", fmt.Errorf("unknown mode %q (want always or triggered)", s)
}

const (
	DefaultFor = 5 * time.Minute // a recording with no "for"
	MaxFor     = time.Hour       // longer ones are cut to this: a forgotten trigger ends
	maxActive  = 1000            // services with a recording at once
)

// Active is one running recording. Service "" is every service.
type Active struct {
	Service     string `json:"service"`
	RemainingMs int64  `json:"remaining_ms"`
}

type conn struct {
	service string
	send    func(record bool) error
	state   int8 // what the library was last told: 1 record, 0 idle, -1 nothing yet
}

// Controller holds the running recordings and tells each connected library
// whether to record.
type Controller struct {
	mode Mode
	log  *slog.Logger
	now  func() time.Time

	mu     sync.Mutex
	local  map[string]time.Time // service -> until, started here
	remote map[string]time.Time // from the gateway
	conns  map[uint64]*conn
}

// New returns a Controller in mode.
func New(mode Mode, log *slog.Logger) *Controller {
	return &Controller{mode: mode, log: log, now: time.Now, local: map[string]time.Time{},
		remote: map[string]time.Time{}, conns: map[uint64]*conn{}}
}

// Mode returns the controller's mode.
func (c *Controller) Mode() Mode { return c.mode }

// Start records service ("" for all) for d from now, or until an already
// running recording of it ends if that is later. It returns the time used.
func (c *Controller) Start(service string, d time.Duration) (time.Duration, error) {
	if d <= 0 {
		d = DefaultFor
	}
	d = min(d, MaxFor)
	c.mu.Lock()
	defer c.mu.Unlock()
	now := c.now()
	c.pruneLocked(now)
	if _, ok := c.local[service]; !ok && len(c.local) >= maxActive {
		return 0, fmt.Errorf("too many recordings at once (%d)", maxActive)
	}
	if until := now.Add(d); until.After(c.local[service]) {
		c.local[service] = until
	}
	c.applyLocked(now)
	return d, nil
}

// Stop ends the recordings of service started here; "" ends all of them.
func (c *Controller) Stop(service string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if service == "" {
		clear(c.local)
	} else {
		delete(c.local, service)
	}
	c.applyLocked(c.now())
}

// SetRemote replaces the recordings the gateway reported.
func (c *Controller) SetRemote(active []Active) {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := c.now()
	clear(c.remote)
	for _, a := range active {
		if a.RemainingMs > 0 && len(c.remote) < maxActive {
			c.remote[a.Service] = now.Add(min(time.Duration(a.RemainingMs)*time.Millisecond, MaxFor))
		}
	}
	c.applyLocked(now)
}

// Active returns the running recordings, by service.
func (c *Controller) Active() []Active {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := c.now()
	c.pruneLocked(now)
	until := map[string]time.Time{}
	for _, m := range []map[string]time.Time{c.local, c.remote} {
		for s, t := range m {
			if t.After(until[s]) {
				until[s] = t
			}
		}
	}
	out := make([]Active, 0, len(until))
	for s, t := range until {
		out = append(out, Active{Service: s, RemainingMs: t.Sub(now).Milliseconds()})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Service < out[j].Service })
	return out
}

// Attach registers a connected library; send delivers a Control message to
// it. The library is told at once whether to record.
func (c *Controller) Attach(id uint64, service string, send func(record bool) error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.conns[id] = &conn{service: service, send: send, state: -1}
	c.applyLocked(c.now())
}

// Detach forgets a connection.
func (c *Controller) Detach(id uint64) {
	c.mu.Lock()
	delete(c.conns, id)
	c.mu.Unlock()
}

// Run ends recordings when their time is up, until ctx is done.
func (c *Controller) Run(ctx context.Context) {
	t := time.NewTicker(250 * time.Millisecond)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			c.mu.Lock()
			now := c.now()
			c.pruneLocked(now)
			c.applyLocked(now)
			c.mu.Unlock()
		}
	}
}

func (c *Controller) pruneLocked(now time.Time) {
	for _, m := range []map[string]time.Time{c.local, c.remote} {
		for s, t := range m {
			if !t.After(now) {
				delete(m, s)
			}
		}
	}
}

func (c *Controller) wantLocked(service string, now time.Time) bool {
	if c.mode == Always {
		return true
	}
	for _, m := range []map[string]time.Time{c.local, c.remote} {
		if m[""].After(now) || (service != "" && m[service].After(now)) {
			return true
		}
	}
	return false
}

// applyLocked tells every library whose state should change. A failed send
// is tried again at the next call.
func (c *Controller) applyLocked(now time.Time) {
	for id, cn := range c.conns {
		want := int8(0)
		if c.wantLocked(cn.service, now) {
			want = 1
		}
		if cn.state == want {
			continue
		}
		if err := cn.send(want == 1); err != nil {
			c.log.Debug("control message not sent; will retry", "conn", id, "err", err)
			continue
		}
		if c.mode == Triggered && (want == 1 || cn.state == 1) {
			c.log.Info("recording switched", "service", cn.service, "conn", id, "on", want == 1)
		}
		cn.state = want
	}
}

// alertBody is the part of a Grafana Alerting or Alertmanager webhook that
// says which alerts fire and for which service.
type alertBody struct {
	Alerts []struct {
		Status string            `json:"status"`
		Labels map[string]string `json:"labels"`
	} `json:"alerts"`
}

// serviceLabels are the alert labels read as the service name, in order.
var serviceLabels = []string{"service_name", "service"}

// Handler serves /api/record:
//
//	POST   ?for=5m&service=x  start (or extend) a recording
//	DELETE ?service=x         stop it
//	GET                       the mode and the running recordings
//
// A POST body may be a Grafana Alerting or Alertmanager webhook: a recording
// starts for the service_name (or service) label of each firing alert, and
// nothing happens when all are resolved. ?service wins over the labels; with
// neither, every service is recorded.
//
// allowed checks the request's token; write is false for GET.
func (c *Controller) Handler(allowed func(w http.ResponseWriter, r *http.Request, write bool) bool) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		write := r.Method != http.MethodGet && r.Method != http.MethodHead
		if !allowed(w, r, write) {
			return
		}
		q := r.URL.Query()
		switch r.Method {
		case http.MethodGet, http.MethodHead:
		case http.MethodDelete:
			c.Stop(q.Get("service"))
		case http.MethodPost:
			d, err := parseFor(q.Get("for"))
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			services, fire := []string{q.Get("service")}, true
			body, _ := io.ReadAll(io.LimitReader(r.Body, 1<<20))
			var a alertBody
			if len(bytes.TrimSpace(body)) > 0 && json.Unmarshal(body, &a) != nil {
				// Not "no body": a cut-off alert would otherwise record every service.
				http.Error(w, "the body is not JSON (send none, or an alert webhook of at most 1 MiB)", http.StatusBadRequest)
				return
			}
			if len(a.Alerts) > 0 {
				var fromLabels []string
				fire = false
				for _, al := range a.Alerts {
					if al.Status != "" && al.Status != "firing" {
						continue
					}
					fire = true
					for _, l := range serviceLabels {
						if v := al.Labels[l]; v != "" {
							fromLabels = append(fromLabels, v)
							break
						}
					}
				}
				if q.Get("service") == "" && len(fromLabels) > 0 {
					services = fromLabels
				}
			}
			for _, s := range services {
				if !fire {
					break
				}
				if len(s) > 256 || strings.ContainsAny(s, "\x00\n\r") {
					http.Error(w, "bad service name", http.StatusBadRequest)
					return
				}
				if _, err := c.Start(s, d); err != nil {
					http.Error(w, err.Error(), http.StatusTooManyRequests)
					return
				}
			}
		default:
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(struct {
			Mode   Mode     `json:"mode"`
			Active []Active `json:"active"`
		}{c.mode, c.Active()})
	})
}

// parseFor reads a duration ("5m", "90s") or a number of seconds.
func parseFor(s string) (time.Duration, error) {
	if s == "" {
		return DefaultFor, nil
	}
	if n, err := strconv.ParseFloat(s, 64); err == nil {
		if !(n > 0 && n <= MaxFor.Seconds()) {
			return 0, fmt.Errorf("for: want up to %v", MaxFor)
		}
		return time.Duration(n * float64(time.Second)), nil
	}
	d, err := time.ParseDuration(s)
	if err != nil || d <= 0 || d > MaxFor {
		return 0, fmt.Errorf("for: want a duration up to %v, like 5m", MaxFor)
	}
	return d, nil
}

// Poll keeps c's remote recordings equal to the gateway's, asking every
// interval until ctx is done. While the gateway doesn't answer, the
// recordings it last reported run out on their own.
func Poll(ctx context.Context, c *Controller, gateway, token string, interval time.Duration, log *slog.Logger) {
	url := strings.TrimRight(gateway, "/") + "/api/record"
	client := &http.Client{Timeout: 5 * time.Second}
	failing := false
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		active, err := fetch(ctx, client, url, token)
		switch {
		case err == nil:
			c.SetRemote(active)
			if failing {
				log.Info("gateway answers again; recordings follow it", "url", url)
			}
			failing = false
		case ctx.Err() == nil && !failing:
			log.Warn("cannot ask the gateway for recordings; retrying", "url", url, "err", err)
			failing = true
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

func fetch(ctx context.Context, client *http.Client, url, token string) ([]Active, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("gateway answered %s", resp.Status)
	}
	var out struct {
		Active []Active `json:"active"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&out); err != nil {
		return nil, err
	}
	return out.Active, nil
}
