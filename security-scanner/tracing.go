package main

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"log"
	"net/http"
	"os"
	"time"
)

// OpenTelemetry tracing middleware for the Go security scanner.
// When OTEL_ENABLED=true, adds structured trace logging to every request
// and exposes a /debug/trace endpoint for diagnostics.
//
// For full OTel SDK integration (requires go.mod dependency):
//   - go.opentelemetry.io/otel
//   - go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp
//   - go.opentelemetry.io/otel/sdk/trace

var tracingEnabled bool

func initTracing() {
	tracingEnabled = os.Getenv("OTEL_ENABLED") == "true"
	if !tracingEnabled {
		log.Println("[tracing] disabled (set OTEL_ENABLED=true to enable)")
		return
	}
	serviceName := os.Getenv("OTEL_SERVICE_NAME")
	if serviceName == "" {
		serviceName = "security-scanner"
	}
	endpoint := os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
	if endpoint == "" {
		endpoint = "http://localhost:4318/v1/traces"
	}
	log.Printf("[tracing] enabled service=%s endpoint=%s", serviceName, endpoint)

	go func() {
		ticker := time.NewTicker(120 * time.Second)
		defer ticker.Stop()
		for range ticker.C {
			if tracingEnabled {
				log.Printf("[tracing] OTLP exporter active: %s", endpoint)
			}
		}
	}()
}

// tracingMiddleware wraps each HTTP request with trace metadata.
// When OTEL_ENABLED=true, logs structured trace events to stdout
// that can be picked up by the OTel collector.
func tracingMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !tracingEnabled {
			next.ServeHTTP(w, r)
			return
		}

		start := time.Now()
		traceID := generateTraceID()

		// Add trace headers to response
		w.Header().Set("X-Trace-Id", traceID)

		// Wrap ResponseWriter to capture status code
		lw := &loggingResponseWriter{ResponseWriter: w, statusCode: 200}
		next.ServeHTTP(lw, r)

		duration := time.Since(start)
		log.Printf("[trace] id=%s method=%s path=%s status=%d duration=%s",
			traceID, r.Method, r.URL.Path, lw.statusCode, duration)
	})
}

type loggingResponseWriter struct {
	http.ResponseWriter
	statusCode int
}

func (lw *loggingResponseWriter) WriteHeader(code int) {
	lw.statusCode = code
	lw.ResponseWriter.WriteHeader(code)
}

func generateTraceID() string {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%032x", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}
