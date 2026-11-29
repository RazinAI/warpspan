package timeline

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// Pusher uploads windows to a gateway in the background. It queues only the
// windows' info and reads each file from the agent's disk when it sends, so a
// gateway outage costs no memory: failed windows are retried with backoff
// (the newest maxPending of them), and Close sends what's left on shutdown.
type Pusher struct {
	url, token string
	store      *Store
	log        *slog.Logger
	client     *http.Client

	mu      sync.Mutex
	pending []WindowInfo // oldest first
	wake    chan struct{}
	done    chan struct{}
	stopped chan struct{}
}

const maxPending = 1000

// NewPusher starts a pusher for gateway (base URL, e.g. http://gateway:9099)
// that reads windows from store.
func NewPusher(store *Store, gateway, token string, log *slog.Logger) *Pusher {
	p := &Pusher{url: strings.TrimRight(gateway, "/") + "/api/windows", token: token, store: store, log: log,
		client: &http.Client{Timeout: 30 * time.Second}, wake: make(chan struct{}, 1),
		done: make(chan struct{}), stopped: make(chan struct{})}
	go p.run()
	return p
}

// Push queues a window; use it as Store.OnWrite.
func (p *Pusher) Push(info WindowInfo, _ []byte) {
	p.mu.Lock()
	p.pending = append(p.pending, info)
	if len(p.pending) > maxPending {
		p.pending = p.pending[len(p.pending)-maxPending:]
	}
	p.mu.Unlock()
	select {
	case p.wake <- struct{}{}:
	default:
	}
}

// Close sends the remaining windows, giving up after timeout.
func (p *Pusher) Close(timeout time.Duration) {
	close(p.done)
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	<-p.stopped
	p.flush(ctx)
}

func (p *Pusher) run() {
	defer close(p.stopped)
	backoff := time.Second
	var lastLog time.Time
	for {
		ctx, cancel := context.WithCancel(context.Background())
		go func() {
			select {
			case <-p.done:
			case <-ctx.Done():
			}
			cancel()
		}()
		err := p.flush(ctx)
		cancel()
		wait := time.Hour
		if err != nil {
			if time.Since(lastLog) > time.Minute {
				p.log.Warn("cannot upload timeline windows to the gateway; retrying", "url", p.url, "err", err)
				lastLog = time.Now()
			}
			wait, backoff = backoff, min(backoff*2, time.Minute)
		} else {
			backoff = time.Second
		}
		select {
		case <-p.done:
			return
		case <-p.wake:
		case <-time.After(wait):
		}
	}
}

// flush sends pending windows oldest first, until one fails.
func (p *Pusher) flush(ctx context.Context) error {
	for {
		p.mu.Lock()
		if len(p.pending) == 0 {
			p.mu.Unlock()
			return nil
		}
		info := p.pending[0]
		p.mu.Unlock()
		err := p.send(ctx, info)
		if err != nil && !os.IsNotExist(err) {
			return err
		}
		p.mu.Lock()
		if len(p.pending) > 0 && p.pending[0].File == info.File {
			p.pending = p.pending[1:]
		}
		p.mu.Unlock()
	}
}

func (p *Pusher) send(ctx context.Context, info WindowInfo) error {
	gz, err := os.ReadFile(p.store.Path(info.File)) // gone (pruned): nothing to send
	if err != nil {
		return err
	}
	meta, err := json.Marshal(info)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.url, bytes.NewReader(gz))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/gzip")
	req.Header.Set("X-Warpspan-Window", string(meta))
	if p.token != "" {
		req.Header.Set("Authorization", "Bearer "+p.token)
	}
	resp, err := p.client.Do(req)
	if err != nil {
		return err
	}
	resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return fmt.Errorf("gateway answered %s", resp.Status)
	}
	return nil
}
