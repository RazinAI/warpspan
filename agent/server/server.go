// Package server accepts connections from libwarpspan.so on a unix
// SOCK_SEQPACKET socket and feeds decoded messages into a Collector.
package server

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/RazinAI/warpspan/agent/collect"
	"github.com/RazinAI/warpspan/agent/record"
	"github.com/RazinAI/warpspan/agent/timeline"
	"github.com/RazinAI/warpspan/agent/wire"
)

// Listen creates the socket at path, replacing a stale socket file. The socket
// is world-writable because injected apps run as arbitrary users; see the
// trust model in docs/protocol.md.
func Listen(path string) (*net.UnixListener, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("create socket dir: %w", err)
	}
	if fi, err := os.Lstat(path); err == nil {
		if fi.Mode()&fs.ModeSocket == 0 {
			return nil, fmt.Errorf("%s exists and is not a socket", path)
		}
		if err := os.Remove(path); err != nil {
			return nil, fmt.Errorf("remove stale socket: %w", err)
		}
	}
	l, err := net.ListenUnix("unixpacket", &net.UnixAddr{Name: path, Net: "unixpacket"})
	if err != nil {
		return nil, err
	}
	if err := os.Chmod(path, 0o777); err != nil {
		l.Close()
		return nil, fmt.Errorf("chmod socket: %w", err)
	}
	return l, nil
}

// MaxConns limits concurrent connections; each holds a goroutine and a
// MaxMessage-sized buffer.
const MaxConns = 1024

// Server reads from connected capture libraries.
type Server struct {
	Collector *collect.Collector
	Timeline  *timeline.Recorder // optional: raw events for the timeline view
	// SpanStages keeps spans' NVTX stage times (SpanNvtxTimes) for the
	// per-span flame graph; off, they are ignored.
	SpanStages bool
	// Record, if set, tells each library whether to record (Control messages).
	Record *record.Controller
	Log    *slog.Logger

	nextID uint64 // only used by the accept loop
	conns  atomic.Int64
	wg     sync.WaitGroup
}

// Serve accepts connections until ctx is cancelled or the listener fails.
func (s *Server) Serve(ctx context.Context, l *net.UnixListener) error {
	stop := context.AfterFunc(ctx, func() { l.Close() })
	defer stop()
	for {
		conn, err := l.AcceptUnix()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				s.wg.Wait()
				return nil
			}
			return err
		}
		if s.conns.Load() >= MaxConns {
			s.Log.Warn("too many connections; rejecting", "max", MaxConns)
			conn.Close()
			continue
		}
		s.nextID++
		id := s.nextID
		s.conns.Add(1)
		s.wg.Add(1)
		go func() {
			defer s.wg.Done()
			defer s.conns.Add(-1)
			s.handle(ctx, id, conn)
		}()
	}
}

func (s *Server) handle(ctx context.Context, id uint64, conn *net.UnixConn) {
	defer conn.Close()
	stop := context.AfterFunc(ctx, func() { conn.Close() })
	defer stop()

	log := s.Log.With("conn", id)
	buf := make([]byte, wire.MaxMessage+1) // one extra byte so oversized messages fail Decode
	var proc *collect.Process
	warnedUnknown := false
	defer func() {
		s.Collector.Close(id)
		if s.Record != nil {
			s.Record.Detach(id)
		}
		if s.Timeline != nil {
			s.Timeline.Close(id)
		}
		if proc != nil {
			log.Info("process disconnected", "pid", proc.PID)
		}
	}()

	for {
		n, _, flags, _, err := conn.ReadMsgUnix(buf, nil)
		if err != nil || n == 0 {
			return // EOF: the process exited
		}
		if flags&syscall.MSG_TRUNC != 0 {
			log.Warn("message truncated; closing connection", "bytes", n)
			return
		}
		msg, err := wire.Decode(buf[:n])
		if errors.Is(err, wire.ErrUnknownType) {
			if !warnedUnknown {
				log.Warn("skipping messages of a type this agent doesn't know (newer capture library?)", "err", err)
				warnedUnknown = true
			}
			continue
		}
		if err != nil {
			log.Warn("bad message; closing connection", "err", err)
			return
		}
		switch m := msg.(type) {
		case *wire.Hello:
			if proc != nil {
				log.Warn("second hello; closing connection")
				return
			}
			proc = s.Collector.Hello(id, m)
			if s.Timeline != nil {
				s.Timeline.Hello(id, proc)
			}
			log.Info("process connected", "pid", m.PID, "service.name", proc.Resource[0].Value)
			if s.Record != nil {
				controlled := false
				for _, kv := range m.Attrs {
					controlled = controlled || kv.Key == wire.HelloControlKey
				}
				if controlled {
					s.Record.Attach(id, proc.Resource[0].Value, func(rec bool) error {
						conn.SetWriteDeadline(time.Now().Add(100 * time.Millisecond))
						_, err := conn.Write(wire.EncodeControl(rec))
						return err
					})
				} else if s.Record.Mode() == record.Triggered {
					log.Warn("this process's capture library is too old to be switched; it records all the time", "pid", m.PID)
				}
			}
		case *wire.Kernels:
			if proc == nil {
				log.Warn("kernels before hello; closing connection")
				return
			}
			s.Collector.Add(id, m)
			if s.Timeline != nil {
				s.Timeline.AddKernels(id, m)
			}
		case *wire.NvtxTimes:
			if proc == nil {
				log.Warn("NVTX times before hello; closing connection")
				return
			}
			s.Collector.AddNvtx(id, m)
		case *wire.SpanParents:
			if proc == nil {
				log.Warn("span parents before hello; closing connection")
				return
			}
			s.Collector.AddSpanParents(id, m)
		case *wire.SpanNvtxTimes:
			if proc == nil {
				log.Warn("span NVTX times before hello; closing connection")
				return
			}
			if s.SpanStages {
				s.Collector.AddSpanNvtx(id, m)
			}
		case *wire.Timeline:
			if proc == nil {
				log.Warn("timeline before hello; closing connection")
				return
			}
			if s.Timeline != nil {
				s.Timeline.AddTimeline(id, m)
			}
		}
	}
}
