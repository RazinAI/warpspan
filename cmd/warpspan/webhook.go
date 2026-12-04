package main

import (
	"context"
	"crypto/tls"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/RazinAI/warpspan/agent/inject"
)

// runWebhook is "warpspan webhook": the mutating admission webhook that adds
// Warpspan to pods labelled warpspan.razin.ai/inject=true (or in a namespace
// labelled so). The chart runs it and registers it with the API server.
func runWebhook(log *slog.Logger, args []string) int {
	fs := flag.NewFlagSet("webhook", flag.ExitOnError)
	listen := fs.String("listen", "0.0.0.0:9443", "address to serve HTTPS on")
	certDir := fs.String("tls-dir", "/etc/warpspan/tls", "directory with tls.crt and tls.key (a kubernetes.io/tls Secret)")
	image := fs.String("inject-image", "ghcr.io/razinai/warpspan-inject", "inject image, without a tag")
	tag := fs.String("inject-tag", version, "inject image tag")
	cuda := fs.String("cuda", "", "default CUDA build, e.g. 12.6: appended to the tag as -cuda12.6; "+
		"a pod's annotation "+inject.AnnotationCUDA+" replaces it")
	socketDir := fs.String("socket-dir", "/var/run/warpspan", "host directory of the agent's socket")
	recordMode := fs.String("record", "always", "the agents' --record mode; with triggered, pods start idle")
	nvtx := fs.Bool("nvtx", true, "also set NVTX_INJECTION64_PATH, for NVTX ranges")
	fs.Parse(args)
	if *recordMode != "always" && *recordMode != "triggered" {
		log.Error("--record must be always or triggered", "record", *recordMode)
		return 2
	}
	crt, key := filepath.Join(*certDir, "tls.crt"), filepath.Join(*certDir, "tls.key")
	if _, err := tls.LoadX509KeyPair(crt, key); err != nil {
		log.Error("cannot load the TLS certificate", "dir", *certDir, "err", err)
		return 1
	}
	opts := inject.Options{Image: *image, Tag: *tag, CUDA: *cuda, SocketDir: *socketDir,
		Triggered: *recordMode == "triggered", NVTX: *nvtx}
	mux := http.NewServeMux()
	mux.Handle("/mutate", inject.Handler(opts, log))
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("ok\n")) })
	hs := &http.Server{Addr: *listen, Handler: mux,
		// Read per handshake, so a renewed Secret is picked up without a restart.
		TLSConfig: &tls.Config{MinVersion: tls.VersionTLS12,
			GetCertificate: func(*tls.ClientHelloInfo) (*tls.Certificate, error) {
				c, err := tls.LoadX509KeyPair(crt, key)
				return &c, err
			}},
		ReadHeaderTimeout: 10 * time.Second, ReadTimeout: 30 * time.Second, WriteTimeout: 30 * time.Second,
		IdleTimeout: 2 * time.Minute}
	log.Info("warpspan webhook started", "version", version, "listen", *listen,
		"image", *image+":"+*tag, "cuda", *cuda, "record", *recordMode)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		hs.Shutdown(sctx)
	}()
	if err := hs.ListenAndServeTLS("", ""); err != nil && err != http.ErrServerClosed {
		log.Error("webhook failed", "err", err)
		return 1
	}
	return 0
}
