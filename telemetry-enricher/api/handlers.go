package api

import (
	"crypto/subtle"
	"encoding/json"
	"log"
	"net/http"
	"os"
	"time"

	"github.com/google/uuid"
	"github.com/quamin/telemetry-enricher/enricher"
	"github.com/quamin/telemetry-enricher/pricing"
)

var enricherAPIKey string

func init() {
	enricherAPIKey = os.Getenv("SERVICE_API_KEY")
	if enricherAPIKey == "" {
		log.Println("[auth] SERVICE_API_KEY not set — authentication disabled")
	}
}

func authMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if enricherAPIKey == "" {
			next.ServeHTTP(w, r)
			return
		}
		sig := r.Header.Get("Authorization")
		if sig == "" {
			http.Error(w, `{"error":"missing Authorization header"}`, http.StatusUnauthorized)
			return
		}
		// Support both "Bearer <key>" and raw key
		provided := sig
		if len(sig) > 7 && sig[:7] == "Bearer " {
			provided = sig[7:]
		}
		if subtle.ConstantTimeCompare([]byte(provided), []byte(enricherAPIKey)) != 1 {
			http.Error(w, `{"error":"invalid API key"}`, http.StatusForbidden)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func securityHeadersMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "DENY")
		w.Header().Set("X-XSS-Protection", "0")
		w.Header().Set("Referrer-Policy", "strict-origin-when-cross-origin")
		next.ServeHTTP(w, r)
	})
}

type ErrorResponse struct {
	Error string `json:"error"`
}

func jsonError(w http.ResponseWriter, msg string, status int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(ErrorResponse{Error: msg})
}

// EnrichHandler handles POST /enrich
func EnrichHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonError(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req enricher.EnrichmentRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		jsonError(w, "invalid request body", http.StatusBadRequest)
		return
	}

	resp := enricher.Enrich(req)

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

// EnrichBatchHandler handles POST /enrich/batch
func EnrichBatchHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonError(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var reqs []enricher.EnrichmentRequest
	if err := json.NewDecoder(r.Body).Decode(&reqs); err != nil {
		jsonError(w, "invalid request body", http.StatusBadRequest)
		return
	}
	if len(reqs) > 500 {
		jsonError(w, "max 500 requests per batch", http.StatusBadRequest)
		return
	}

	results := make([]enricher.EnrichmentResponse, 0, len(reqs))
	for _, req := range reqs {
		results = append(results, enricher.Enrich(req))
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(results)
}

// ModelsHandler handles GET /pricing/models
func ModelsHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		jsonError(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	models := pricing.AllModels()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(models)
}

// ProbeHandler handles POST /discover/probe
func ProbeHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonError(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var body struct {
		URL string `json:"url"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		jsonError(w, "invalid request body", http.StatusBadRequest)
		return
	}

	probe := enricher.ProbeProviders(body.URL)
	if probe == nil {
		jsonError(w, "no URL provided", http.StatusBadRequest)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(probe)
}

// EnrichResponseBodyHandler handles POST /enrich/from-response
// Takes a raw provider response body and enriches it.
func EnrichResponseBodyHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonError(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var body json.RawMessage
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		jsonError(w, "invalid JSON body", http.StatusBadRequest)
		return
	}

	resp, err := enricher.EnrichFromResponseBody(body)
	if err != nil {
		jsonError(w, err.Error(), http.StatusUnprocessableEntity)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

// HealthHandler handles GET /health
func HealthHandler(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"status":    "ok",
		"service":   "telemetry-enricher",
		"version":   "1.0.0",
		"timestamp": time.Now().UTC().Format(time.RFC3339),
		"models":    len(pricing.AllModels()),
	})
}

// Router returns the HTTP handler with all routes registered.
func Router() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", HealthHandler)
	mux.HandleFunc("/enrich", EnrichHandler)
	mux.HandleFunc("/enrich/batch", EnrichBatchHandler)
	mux.HandleFunc("/enrich/from-response", EnrichResponseBodyHandler)
	mux.HandleFunc("/pricing/models", ModelsHandler)
	mux.HandleFunc("/discover/probe", ProbeHandler)
	return authMiddleware(securityHeadersMiddleware(withLogging(mux)))
}

func withLogging(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rid := r.Header.Get("X-Request-Id")
		if rid == "" {
			rid = uuid.New().String()
		}
		w.Header().Set("X-Request-Id", rid)
		lw := &responseWriter{ResponseWriter: w, status: 200}
		next.ServeHTTP(lw, r)
		log.Printf("[%s] %s %s %d %s", rid, r.Method, r.URL.Path, lw.status, time.Since(start))
	})
}

type responseWriter struct {
	http.ResponseWriter
	status int
}

func (rw *responseWriter) WriteHeader(code int) {
	rw.status = code
	rw.ResponseWriter.WriteHeader(code)
}
