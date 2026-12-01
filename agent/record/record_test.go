package record

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func quiet() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

type lib struct{ got []bool }

func (l *lib) send(rec bool) error { l.got = append(l.got, rec); return nil }

func (l *lib) last() string {
	if len(l.got) == 0 {
		return "nothing"
	}
	if l.got[len(l.got)-1] {
		return "record"
	}
	return "idle"
}

func TestTriggered(t *testing.T) {
	now := time.Unix(1000, 0)
	c := New(Triggered, quiet())
	c.now = func() time.Time { return now }
	tick := func() {
		c.mu.Lock()
		c.pruneLocked(now)
		c.applyLocked(now)
		c.mu.Unlock()
	}
	a, b := &lib{}, &lib{}
	c.Attach(1, "a", a.send)
	c.Attach(2, "b", b.send)
	if a.last() != "idle" || b.last() != "idle" {
		t.Fatalf("a new library should be told to stay idle: a %s, b %s", a.last(), b.last())
	}
	if _, err := c.Start("a", time.Minute); err != nil {
		t.Fatal(err)
	}
	if a.last() != "record" || b.last() != "idle" {
		t.Fatalf("only service a should record: a %s, b %s", a.last(), b.last())
	}
	c.Start("a", 10*time.Second) // shorter: doesn't cut the running one
	now = now.Add(30 * time.Second)
	tick()
	if a.last() != "record" {
		t.Fatal("a shorter trigger cut a running recording")
	}
	now = now.Add(31 * time.Second)
	tick()
	if a.last() != "idle" || len(c.Active()) != 0 {
		t.Fatalf("the recording should have ended: a %s, active %+v", a.last(), c.Active())
	}
	c.Start("", 3*time.Hour) // every service; cut to MaxFor
	if a.last() != "record" || b.last() != "record" {
		t.Fatalf("both should record: a %s, b %s", a.last(), b.last())
	}
	if act := c.Active(); len(act) != 1 || act[0].RemainingMs != MaxFor.Milliseconds() {
		t.Fatalf("active: %+v", act)
	}
	c.Stop("")
	if a.last() != "idle" || b.last() != "idle" {
		t.Fatalf("stopped: a %s, b %s", a.last(), b.last())
	}
	// From the gateway.
	c.SetRemote([]Active{{Service: "b", RemainingMs: 5000}})
	if a.last() != "idle" || b.last() != "record" {
		t.Fatalf("gateway recording of b: a %s, b %s", a.last(), b.last())
	}
	c.SetRemote(nil)
	if b.last() != "idle" {
		t.Fatal("gateway recording gone, b still records")
	}
	n := len(a.got)
	tick()
	if len(a.got) != n {
		t.Error("a library was told again what it already does")
	}
}

func TestAlwaysTellsLibrariesToRecord(t *testing.T) {
	c := New(Always, quiet())
	a := &lib{}
	c.Attach(1, "a", a.send) // a library started idle still records under this agent
	if a.last() != "record" {
		t.Fatalf("got %s", a.last())
	}
}

func TestHandler(t *testing.T) {
	c := New(Triggered, quiet())
	h := c.Handler(func(w http.ResponseWriter, r *http.Request, write bool) bool {
		if write && r.Header.Get("Authorization") != "Bearer up" {
			http.Error(w, "no", http.StatusUnauthorized)
			return false
		}
		return true
	})
	do := func(method, target, body string, auth bool) (int, []Active) {
		req := httptest.NewRequest(method, target, strings.NewReader(body))
		if auth {
			req.Header.Set("Authorization", "Bearer up")
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		var out struct{ Active []Active }
		json.Unmarshal(w.Body.Bytes(), &out)
		return w.Code, out.Active
	}
	if code, _ := do("POST", "/api/record?for=1m", "", false); code != http.StatusUnauthorized {
		t.Fatalf("POST without the token: %d", code)
	}
	if code, act := do("GET", "/api/record", "", false); code != 200 || len(act) != 0 {
		t.Fatalf("GET: %d %+v", code, act)
	}
	// A Grafana Alerting webhook: one firing alert with a service, one resolved.
	alert := `{"status":"firing","alerts":[
		{"status":"firing","labels":{"alertname":"slow","service_name":"argus"}},
		{"status":"resolved","labels":{"service_name":"other"}}]}`
	code, act := do("POST", "/api/record?for=90", alert, true)
	if code != 200 || len(act) != 1 || act[0].Service != "argus" || act[0].RemainingMs > 90000 || act[0].RemainingMs < 89000 {
		t.Fatalf("alert webhook: %d %+v", code, act)
	}
	// All resolved: nothing starts.
	if _, act := do("POST", "/api/record", `{"status":"resolved","alerts":[{"status":"resolved","labels":{"service":"x"}}]}`, true); len(act) != 1 {
		t.Fatalf("a resolved alert started a recording: %+v", act)
	}
	// ?service wins over the labels; no labels and no service: everything.
	if _, act := do("POST", "/api/record?service=mine", alert, true); len(act) != 2 || act[1].Service != "mine" {
		t.Fatalf("?service: %+v", act)
	}
	if _, act := do("POST", "/api/record", "", true); len(act) != 3 || act[0].Service != "" {
		t.Fatalf("no service: %+v", act)
	}
	if code, _ := do("POST", "/api/record?for=2h", "", true); code != http.StatusBadRequest {
		t.Fatalf("for=2h: %d", code)
	}
	if _, act := do("DELETE", "/api/record?service=argus", "", true); len(act) != 2 {
		t.Fatalf("after stopping argus: %+v", act)
	}
	if _, act := do("DELETE", "/api/record", "", true); len(act) != 0 {
		t.Fatalf("after stopping all: %+v", act)
	}
}

func TestPollFollowsGateway(t *testing.T) {
	gw := New(Triggered, quiet())
	srv := httptest.NewServer(gw.Handler(func(http.ResponseWriter, *http.Request, bool) bool { return true }))
	defer srv.Close()
	gw.Start("svc", time.Minute)
	c := New(Triggered, quiet())
	a := &lib{}
	c.Attach(1, "svc", a.send)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	go Poll(ctx, c, srv.URL, "", 10*time.Millisecond, quiet())
	waitFor(t, func() bool { c.mu.Lock(); defer c.mu.Unlock(); return a.last() == "record" })
	if got := gw.Services(); len(got) != 1 || got[0] != "svc" {
		t.Errorf("gateway lists %v, want the polling agent's service", got)
	}
	gw.Stop("svc")
	waitFor(t, func() bool { c.mu.Lock(); defer c.mu.Unlock(); return a.last() == "idle" })
}

// A gateway from before agents reported their services answers 405 to PUT.
func TestPollOldGateway(t *testing.T) {
	gw := New(Triggered, quiet())
	h := gw.Handler(func(http.ResponseWriter, *http.Request, bool) bool { return true })
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPut {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		h.ServeHTTP(w, r)
	}))
	defer srv.Close()
	gw.Start("svc", time.Minute)
	c := New(Triggered, quiet())
	a := &lib{}
	c.Attach(1, "svc", a.send)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	go Poll(ctx, c, srv.URL, "", 10*time.Millisecond, quiet())
	waitFor(t, func() bool { c.mu.Lock(); defer c.mu.Unlock(); return a.last() == "record" })
}

func TestSeenExpires(t *testing.T) {
	c := New(Triggered, quiet())
	now := time.Unix(1000, 0)
	c.now = func() time.Time { return now }
	c.Seen([]string{"a", "", "b"})
	if got := c.Services(); len(got) != 2 {
		t.Fatalf("got %v, want a and b", got)
	}
	now = now.Add(seenFor + time.Second)
	if got := c.Services(); len(got) != 0 {
		t.Errorf("got %v after %v, want none", got, seenFor)
	}
}

func waitFor(t *testing.T, ok func() bool) {
	t.Helper()
	for i := 0; i < 500; i++ {
		if ok() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("timed out")
}
