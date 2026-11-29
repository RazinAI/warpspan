package timeline

import (
	"bytes"
	"compress/gzip"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/RazinAI/warpspan/agent/collect"
)

// WindowInfo describes one stored window; it is kept next to the trace as
// <name>.json.
type WindowInfo struct {
	File    string    `json:"file"`
	Service string    `json:"service"`
	Node    string    `json:"node,omitempty"` // the agent's --node-name
	PID     uint32    `json:"pid"`
	Start   time.Time `json:"start"`
	End     time.Time `json:"end"`
	Reason  string    `json:"reason"`        // periodic, slowest
	Cut     bool      `json:"cut,omitempty"` // began before the oldest event still in the agent's buffer
	TraceID string    `json:"trace_id,omitempty"`
	SpanID  string    `json:"span_id,omitempty"`
	Bytes   int64     `json:"bytes"`
	written time.Time // file time: what MaxAge counts from (window times come from the app's clocks)
}

// validate checks a window's info, as uploaded to a gateway: bounded strings,
// a file name tied to the node, and times near now.
func (w WindowInfo) validate(now time.Time) error {
	for _, f := range []string{w.Service, w.Node, w.Reason, w.TraceID, w.SpanID, w.File} {
		if len(f) > 256 {
			return fmt.Errorf("timeline: window field longer than 256 bytes")
		}
	}
	if w.Node != "" && !strings.HasPrefix(w.File, unsafeChars.ReplaceAllString(w.Node, "_")+"-") {
		return fmt.Errorf("timeline: window file %q doesn't belong to node %q", w.File, w.Node)
	}
	if w.End.Before(w.Start) || w.Start.Before(now.Add(-30*24*time.Hour)) || w.End.After(now.Add(time.Hour)) {
		return fmt.Errorf("timeline: window times %v..%v out of range", w.Start, w.End)
	}
	return nil
}

// Store keeps windows as files in a directory, within a size and age limit.
// The list of windows is read from the directory once and then kept in
// memory.
type Store struct {
	Dir      string
	MaxBytes int64
	MaxAge   time.Duration
	Node     string // set by agents: recorded in each window, and in its file name
	// OnWrite, if set, is called (outside the lock) with every window this
	// store writes itself, e.g. to push it to a gateway.
	OnWrite func(info WindowInfo, gz []byte)
	mu      sync.Mutex
	index   []WindowInfo // newest first; nil until loaded
	loaded  bool
}

var unsafeChars = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

// Write stores one window's trace.
func (s *Store) Write(p *collect.Process, w window, trace []byte) error {
	service := p.Resource[0].Value
	start := time.Unix(0, int64(w.start)+w.offset)
	end := time.Unix(0, int64(w.end)+w.offset)
	name := fmt.Sprintf("%s-%d-%d-%s", unsafeChars.ReplaceAllString(service, "_"), start.UnixMilli(), p.PID, w.reason)
	if s.Node != "" { // windows from many nodes meet at a gateway: pids aren't unique there
		name = unsafeChars.ReplaceAllString(s.Node, "_") + "-" + name
	}
	// Gzipped: begin/end events compress well, and Perfetto reads gzip.
	var gz bytes.Buffer
	zw, _ := gzip.NewWriterLevel(&gz, gzip.BestSpeed)
	zw.Write(trace)
	zw.Close()
	info := WindowInfo{File: name + ".pftrace.gz", Service: service, Node: s.Node, PID: p.PID, Start: start, End: end,
		Reason: w.reason, Cut: w.cut, Bytes: int64(gz.Len())}
	if w.span != [8]byte{} {
		info.TraceID, info.SpanID = hex.EncodeToString(w.trace[:]), hex.EncodeToString(w.span[:])
	}
	if err := s.Put(info, gz.Bytes()); err != nil {
		return err
	}
	if s.OnWrite != nil {
		s.OnWrite(info, gz.Bytes())
	}
	return nil
}

// Put stores a window: its gzipped trace and info. Agents call it through
// Write; a gateway calls it for windows agents upload.
func (s *Store) Put(info WindowInfo, gz []byte) error {
	if s.Path(info.File) == "" {
		return fmt.Errorf("timeline: bad window file name %q", info.File)
	}
	info.Bytes, info.written = int64(len(gz)), time.Now()
	name := strings.TrimSuffix(info.File, ".pftrace.gz")
	meta, err := json.Marshal(info)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.loadLocked(); err != nil {
		return err
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return err
	}
	if err := writeAtomic(filepath.Join(s.Dir, info.File), gz); err != nil {
		return err
	}
	if err := writeAtomic(filepath.Join(s.Dir, name+".json"), meta); err != nil {
		os.Remove(filepath.Join(s.Dir, info.File))
		return err
	}
	s.index = slices.DeleteFunc(s.index, func(w WindowInfo) bool { return w.File == info.File }) // re-upload
	s.index = append(s.index, info)
	sort.SliceStable(s.index, func(i, j int) bool { return s.index[i].Start.After(s.index[j].Start) })
	s.pruneLocked()
	return nil
}

func writeAtomic(path string, data []byte) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// List returns the windows overlapping [from, to] for service ("" for all),
// newest first.
func (s *Store) List(service string, from, to time.Time) ([]WindowInfo, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.loadLocked(); err != nil {
		return nil, err
	}
	var out []WindowInfo
	for _, w := range s.index {
		if (service == "" || w.Service == service) && !w.End.Before(from) && !w.Start.After(to) {
			out = append(out, w)
		}
	}
	return out, nil
}

// loadLocked reads the directory once: windows from earlier runs, and
// leftovers of a crash (temporary files, a trace without its sidecar), which
// are removed.
func (s *Store) loadLocked() error {
	if s.loaded {
		return nil
	}
	entries, err := os.ReadDir(s.Dir)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	s.loaded = true
	traces := map[string]bool{}
	for _, e := range entries {
		name := e.Name()
		switch {
		case strings.HasSuffix(name, ".tmp"):
			os.Remove(filepath.Join(s.Dir, name))
		case strings.HasSuffix(name, ".pftrace.gz"):
			traces[name] = true
		case strings.HasSuffix(name, ".json"):
			b, err := os.ReadFile(filepath.Join(s.Dir, name))
			var w WindowInfo
			if err != nil || json.Unmarshal(b, &w) != nil || s.Path(w.File) == "" {
				os.Remove(filepath.Join(s.Dir, name))
				continue
			}
			if fi, err := e.Info(); err == nil {
				w.written = fi.ModTime()
			}
			s.index = append(s.index, w)
		}
	}
	have := map[string]bool{}
	for _, w := range s.index {
		have[w.File] = true
	}
	for t := range traces {
		if !have[t] {
			os.Remove(filepath.Join(s.Dir, t))
		}
	}
	sort.SliceStable(s.index, func(i, j int) bool { return s.index[i].Start.After(s.index[j].Start) })
	return nil
}

// pruneLocked deletes the windows written longest ago past MaxBytes, and any
// written more than MaxAge ago. It goes by when windows were written, not by
// their (app-supplied) times.
func (s *Store) pruneLocked() {
	byWritten := append([]WindowInfo(nil), s.index...)
	sort.SliceStable(byWritten, func(i, j int) bool { return byWritten[i].written.After(byWritten[j].written) })
	var total int64
	drop := map[string]bool{}
	for _, w := range byWritten {
		total += w.Bytes
		if (s.MaxBytes > 0 && total > s.MaxBytes) || (s.MaxAge > 0 && time.Since(w.written) > s.MaxAge) {
			base := strings.TrimSuffix(w.File, ".pftrace.gz")
			os.Remove(filepath.Join(s.Dir, w.File))
			os.Remove(filepath.Join(s.Dir, base+".json"))
			drop[w.File] = true
		}
	}
	if len(drop) > 0 {
		s.index = slices.DeleteFunc(s.index, func(w WindowInfo) bool { return drop[w.File] })
	}
}

// Path returns the file path of a stored window, or "" if name isn't one.
func (s *Store) Path(name string) string {
	stem := strings.TrimSuffix(name, ".pftrace.gz")
	if name != filepath.Base(name) || stem == name || stem == "" || strings.HasPrefix(stem, ".") || unsafeChars.MatchString(stem) {
		return ""
	}
	return filepath.Join(s.Dir, name)
}
