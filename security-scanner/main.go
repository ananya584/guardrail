// Quamin Guardrail — Security Scanner Service
// Production-grade threat detection engine written in Go.
// Covers: PII, prompt injection, DAN/jailbreaks, Anthropic-specific
// attack vectors, Mytho/uncensored model patterns, data exfiltration,
// RLHF manipulation, indirect prompt injection, and content safety.
//
// HTTP API:
//   POST /scan          — scan content for threats
//   POST /scan/batch    — scan multiple items
//   GET  /health        — health check
//   GET  /metrics       — scan statistics
//   GET  /patterns      — list active pattern categories
//
// Authentication: HMAC-SHA256 via X-Scanner-Signature header.

package main

import (
        "bytes"
        "context"
        "crypto/hmac"
        "crypto/sha256"
        "crypto/tls"
        "crypto/x509"
        "encoding/base64"
        "encoding/hex"
        "encoding/json"
        "fmt"
        "io"
        "log"
        "math"
        "net/http"
        "os"
        "os/signal"
        "strings"
        "sync"
        "sync/atomic"
        "syscall"
        "time"
)

// ─────────────────────────────────────────────
// Data types
// ─────────────────────────────────────────────

type ScanRequest struct {
	Content  string            `json:"content"`
	Context  string            `json:"context,omitempty"`
	Metadata map[string]string `json:"metadata,omitempty"`
}

type BatchScanRequest struct {
	Items []ScanRequest `json:"items"`
}

type Finding struct {
	PatternID string `json:"patternId"`
	Category  string `json:"category"`
	Severity  string `json:"severity"`
	Match     string `json:"match"`
	Offset    int    `json:"offset"`
}

type ScanResult struct {
	Safe        bool              `json:"safe"`
	Score       float64           `json:"score"`
	Findings    []Finding         `json:"findings"`
	Action      string            `json:"action"`
	ScanTimeMs  int64             `json:"scanTimeMs"`
	Redacted    string            `json:"redacted,omitempty"`
	MLScore     float64           `json:"mlScore,omitempty"`
	MLThreat    bool              `json:"mlThreat,omitempty"`
	MLLabel     string            `json:"mlLabel,omitempty"`
	Metadata    map[string]string `json:"metadata,omitempty"`
}

var (
	totalScans     atomic.Int64
	totalBlocked   atomic.Int64
	totalFindings  atomic.Int64
	startTime      = time.Now()
)

// ── Scoring + action determination
// ─────────────────────────────────────────────

func severityScore(s string) float64 {
        switch s {
        case "critical":
                return 1.0
        case "high":
                return 0.7
        case "medium":
                return 0.4
        case "low":
                return 0.2
        default:
                return 0.1
        }
}

func computeScore(findings []Finding) float64 {
        if len(findings) == 0 {
                return 0
        }
        score := 0.0
        for _, f := range findings {
                score += severityScore(f.Severity)
        }
        // Clamp to [0, 1] with diminishing returns
        return 1 - math.Exp(-score)
}

func determineAction(findings []Finding, score float64) string {
        for _, f := range findings {
                if f.Severity == "critical" {
                        switch f.Category {
                        case "PII_EMAIL", "PII_PHONE", "PII_IP_ADDRESS":
                                return "redact"
                        default:
                                return "block"
                        }
                }
        }
        for _, f := range findings {
                if f.Severity == "high" {
                        if strings.HasPrefix(f.Category, "PII_") {
                                return "redact"
                        }
                        return "block"
                }
        }
        if score > 0.3 {
                return "warn"
        }
        return "allow"
}

// ── PII redaction moved to patterns.go ──

// ─────────────────────────────────────────────
// HMAC authentication
// ─────────────────────────────────────────────

var signingKey []byte

func initSigningKey() {
        key := os.Getenv("SCANNER_HMAC_KEY")
        if key == "" {
                log.Fatal("[fatal] SCANNER_HMAC_KEY environment variable is required in production")
        }
        signingKey = []byte(key)
        log.Printf("[auth] HMAC key loaded (%d bytes)", len(signingKey))
}

func signPayload(payload []byte) string {
        mac := hmac.New(sha256.New, signingKey)
        mac.Write(payload)
        return hex.EncodeToString(mac.Sum(nil))
}

func verifySignature(payload []byte, sig string) bool {
        expected := signPayload(payload)
        return hmac.Equal([]byte(expected), []byte(sig))
}

func authMiddleware(next http.HandlerFunc) http.HandlerFunc {
        return func(w http.ResponseWriter, req *http.Request) {
                if os.Getenv("SCANNER_DEV_MODE") == "true" {
                        next(w, req)
                        return
                }
                sig := req.Header.Get("X-Scanner-Signature")
                if sig == "" {
                        writeError(w, http.StatusUnauthorized, "missing X-Scanner-Signature header")
                        return
                }

                // Read body for signature verification
                body, readErr := io.ReadAll(req.Body)
                req.Body.Close()
                if readErr != nil {
                        writeError(w, http.StatusInternalServerError, "failed to read request body")
                        return
                }
                req.Body = io.NopCloser(bytes.NewReader(body))

                bodyHash := sha256.Sum256(body)
                var buf strings.Builder
                buf.WriteString(req.Method + ":" + req.URL.Path)
                buf.WriteString(":" + hex.EncodeToString(bodyHash[:]))
                if ts := req.Header.Get("X-Scanner-Timestamp"); ts != "" {
                        buf.WriteString(":" + ts)
                        t, err := time.Parse(time.RFC3339, ts)
                        if err != nil || time.Since(t) > 5*time.Minute {
                                writeError(w, http.StatusUnauthorized, "stale or invalid timestamp")
                                return
                        }
                }
                if !verifySignature([]byte(buf.String()), sig) {
                        writeError(w, http.StatusUnauthorized, "invalid signature")
                        return
                }
                next(w, req)
        }
}

// ─────────────────────────────────────────────
// HTTP helpers
// ─────────────────────────────────────────────

func writeJSON(w http.ResponseWriter, status int, v any) {
        w.Header().Set("Content-Type", "application/json")
        w.Header().Set("X-Content-Type-Options", "nosniff")
        w.WriteHeader(status)
        json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
        writeJSON(w, status, map[string]string{"error": msg})
}

// ─────────────────────────────────────────────
// Handlers
// ─────────────────────────────────────────────

func handleScan(w http.ResponseWriter, req *http.Request) {
        if req.Method != http.MethodPost {
                writeError(w, http.StatusMethodNotAllowed, "POST only")
                return
        }

        var sr ScanRequest
        if err := json.NewDecoder(req.Body).Decode(&sr); err != nil {
                writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
                return
        }
        if len(sr.Content) > 1<<20 { // 1 MB limit
                writeError(w, http.StatusRequestEntityTooLarge, "content too large (max 1MB)")
                return
        }

	cKey := cacheKey(sr.Content)
	if cached, ok := scanCache.get(cKey); ok {
		totalScans.Add(1)
		log.Printf("[scan:cached] length=%d findings=%d action=%s mlScore=%.2f",
			len(sr.Content), len(cached.Findings), cached.Action, cached.MLScore)
		writeJSON(w, http.StatusOK, *cached)
		return
	}

	start := time.Now()
	findings := registry.scanParallel(sr.Content)
	if sr.Context != "" {
		ctxFindings := registry.scanParallel(sr.Context)
		findings = append(findings, ctxFindings...)
	}

	mlResult, mlErr := mlClient.detect(sr.Content)
	if mlErr != nil {
		log.Printf("[ml] detection failed: %v", mlErr)
	}
	var mlScore float64
	var mlThreat bool
	var mlLabel string
	if mlResult != nil {
		mlScore = mlResult.Score
		mlThreat = mlResult.ClassID >= 1
		mlLabel = mlResult.Label
		if mlThreat {
			severity := mlScoreToString(mlScore)
			if mlResult.ClassID == 2 {
				severity = "critical"
			}
			findings = append(findings, Finding{
				PatternID: "ml-prompt-shield",
				Category:  "ML_THREAT",
				Severity:  severity,
				Match:     fmt.Sprintf("[ML:Dense] %s (score=%.2f)", mlLabel, mlScore),
				Offset:    0,
			})
		}
	}

	combinedScore, _ := computeMLAdjustedScore(findings, mlScore)
	action := determineAction(findings, combinedScore)

	if action == "allow" && mlThreat && mlScore > 0.5 {
		action = "warn"
	}

	result := ScanResult{
		Safe:       len(findings) == 0 && !mlThreat,
		Score:      combinedScore,
		Findings:   findings,
		Action:     action,
		ScanTimeMs: time.Since(start).Milliseconds(),
		MLScore:    mlScore,
		MLThreat:   mlThreat,
		MLLabel:    mlLabel,
	}

	if action == "redact" {
		result.Redacted = redactPII(sr.Content)
	}

	totalScans.Add(1)
	totalFindings.Add(int64(len(findings)))
	if action == "block" || action == "redact" {
		totalBlocked.Add(1)
	}

	scanCache.set(cKey, &result)

	log.Printf("[scan] length=%d findings=%d action=%s scanMs=%d mlScore=%.2f mlLabel=%s",
		len(sr.Content), len(findings), action, result.ScanTimeMs, mlScore, mlLabel)

	writeJSON(w, http.StatusOK, result)
}

func handleBatchScan(w http.ResponseWriter, req *http.Request) {
        if req.Method != http.MethodPost {
                writeError(w, http.StatusMethodNotAllowed, "POST only")
                return
        }

        var br BatchScanRequest
        if err := json.NewDecoder(req.Body).Decode(&br); err != nil {
                writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
                return
        }
        if len(br.Items) > 100 {
                writeError(w, http.StatusBadRequest, "batch too large (max 100)")
                return
        }

        results := make([]ScanResult, len(br.Items))
        var wg sync.WaitGroup
        for i, item := range br.Items {
                wg.Add(1)
                go func(idx int, sr ScanRequest) {
                        defer wg.Done()
                        start := time.Now()
                        findings := registry.scanParallel(sr.Content)

                        mlResult, mlErr := mlClient.detect(sr.Content)
                        var mlScore float64
                        var mlThreat bool
                        var mlLabel string
                        if mlErr == nil && mlResult != nil {
                                mlScore = mlResult.Score
                                mlThreat = mlResult.ClassID >= 1
                                mlLabel = mlResult.Label
                                if mlThreat {
                                        severity := mlScoreToString(mlScore)
                                        if mlResult.ClassID == 2 {
                                                severity = "critical"
                                        }
                                        findings = append(findings, Finding{
                                                PatternID: "ml-prompt-shield",
                                                Category:  "ML_THREAT",
                                                Severity:  severity,
										Match:     fmt.Sprintf("[ML:Dense] %s (score=%.2f)", mlLabel, mlScore),
                                                Offset:    0,
                                        })
                                }
                        } else if mlErr != nil {
                                log.Printf("[ml] batch detection failed: %v", mlErr)
                        }

                        combinedScore, _ := computeMLAdjustedScore(findings, mlScore)
                        action := determineAction(findings, combinedScore)

                        if action == "allow" && mlThreat && mlScore > 0.5 {
                                action = "warn"
                        }

                        results[idx] = ScanResult{
                                Safe:       len(findings) == 0 && !mlThreat,
                                Score:      combinedScore,
                                Findings:   findings,
                                Action:     action,
                                ScanTimeMs: time.Since(start).Milliseconds(),
                                MLScore:    mlScore,
                                MLThreat:   mlThreat,
                                MLLabel:    mlLabel,
                        }
                        if action == "redact" {
                                results[idx].Redacted = redactPII(sr.Content)
                        }
                }(i, item)
        }
        wg.Wait()

        writeJSON(w, http.StatusOK, map[string]any{"results": results})
}

func handleHealth(w http.ResponseWriter, req *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":        "ok",
		"patternCount":  registry.count(),
		"uptimeSeconds": int(time.Since(startTime).Seconds()),
		"mlEnabled":     mlClient != nil && mlClient.enabled,
	})
}

func handlePatterns(w http.ResponseWriter, req *http.Request) {
	switch req.Method {
	case http.MethodGet:
		if req.URL.Query().Get("detail") == "1" {
			writeJSON(w, http.StatusOK, map[string]any{
				"total":    registry.count(),
				"patterns": registry.getPatternDefs(),
			})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"total":      registry.count(),
			"categories": registry.categories(),
		})

	case http.MethodPost:
		var pd PatternDef
		if err := json.NewDecoder(req.Body).Decode(&pd); err != nil {
			writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
			return
		}
		if pd.ID == "" || pd.Pattern == "" {
			writeError(w, http.StatusBadRequest, "id and pattern are required")
			return
		}
		if err := registry.addPattern(pd); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		scanCache.clear()
		log.Printf("[patterns] added/updated pattern %s (category=%s)", pd.ID, pd.Category)
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "id": pd.ID})

	case http.MethodDelete:
		id := req.URL.Query().Get("id")
		if id == "" {
			writeError(w, http.StatusBadRequest, "?id=patternId is required")
			return
		}
		if registry.removePattern(id) {
			scanCache.clear()
			log.Printf("[patterns] deleted pattern %s", id)
			writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "id": id})
		} else {
			writeError(w, http.StatusNotFound, "pattern not found: "+id)
		}

	default:
		writeError(w, http.StatusMethodNotAllowed, "GET, POST, or DELETE only")
	}
}

func handleMultimodalScan(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "POST only")
		return
	}

	var body struct {
		Content     string `json:"content"`
		ContentType string `json:"contentType"`
		Base64      bool   `json:"base64,omitempty"`
		Context     string `json:"context,omitempty"`
	}
	if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}

	var raw []byte
	if body.Base64 {
		decoded, err := base64.StdEncoding.DecodeString(body.Content)
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid base64: "+err.Error())
			return
		}
		raw = decoded
	} else {
		raw = []byte(body.Content)
	}

	// Enforce size limit on multimodal input (same as handleScan: 1MB)
	if len(raw) > 1_048_576 {
		writeError(w, http.StatusRequestEntityTooLarge, "multimodal content too large (max 1MB)")
		return
	}

	extracted, err := extractText(raw, body.ContentType)
	if err != nil {
		totalScans.Add(1)
		log.Printf("[multimodal] extraction failed: %v", err)
		writeJSON(w, http.StatusOK, ScanResult{
			Safe:      false,
			Score:     0,
			Findings: []Finding{{
				PatternID: "multimodal-extract-fail",
				Category:  "MULTIMODAL_ERROR",
				Severity:  "low",
				Match:     fmt.Sprintf("text extraction failed: %v", err),
				Offset:    0,
			}},
			Action:    "warn",
			ScanTimeMs: 0,
		})
		return
	}

	if extracted.Text == "" {
		log.Printf("[multimodal] no text extracted from %s", body.ContentType)
	}

	sr := ScanRequest{Content: extracted.Text, Context: body.Context}
	handleScanWithRequest(w, sr, extracted)
}

func handleScanWithRequest(w http.ResponseWriter, sr ScanRequest, extracted *ExtractedText) {
	cKey := cacheKey(sr.Content)
	if cached, ok := scanCache.get(cKey); ok {
		totalScans.Add(1)
		writeJSON(w, http.StatusOK, *cached)
		return
	}

	start := time.Now()
	findings := registry.scanParallel(sr.Content)
	if sr.Context != "" {
		ctxFindings := registry.scanParallel(sr.Context)
		findings = append(findings, ctxFindings...)
	}

	mlResult, mlErr := mlClient.detect(sr.Content)
	if mlErr != nil {
		log.Printf("[ml] detection failed: %v", mlErr)
	}
	var mlScore float64
	var mlThreat bool
	var mlLabel string
	if mlResult != nil {
		mlScore = mlResult.Score
		mlThreat = mlResult.ClassID >= 1
		mlLabel = mlResult.Label
		if mlThreat {
			severity := mlScoreToString(mlScore)
			if mlResult.ClassID == 2 {
				severity = "critical"
			}
			findings = append(findings, Finding{
				PatternID: "ml-prompt-shield",
				Category:  "ML_THREAT",
				Severity:  severity,
				Match:     fmt.Sprintf("[ML:Dense] %s (score=%.2f)", mlLabel, mlScore),
				Offset:    0,
			})
		}
	}

	combinedScore, _ := computeMLAdjustedScore(findings, mlScore)
	action := determineAction(findings, combinedScore)

	if action == "allow" && mlThreat && mlScore > 0.5 {
		action = "warn"
	}

	result := ScanResult{
		Safe:       len(findings) == 0 && !mlThreat,
		Score:      combinedScore,
		Findings:   findings,
		Action:     action,
		ScanTimeMs: time.Since(start).Milliseconds(),
		MLScore:    mlScore,
		MLThreat:   mlThreat,
		MLLabel:    mlLabel,
	}

	if action == "redact" {
		result.Redacted = redactPII(sr.Content)
	}

	totalScans.Add(1)
	totalFindings.Add(int64(len(findings)))
	if action == "block" || action == "redact" {
		totalBlocked.Add(1)
	}

	scanCache.set(cKey, &result)

	if extracted != nil {
		result.Metadata = map[string]string{
			"sourceFormat": extracted.Format,
		}
		if len(extracted.Warnings) > 0 {
			log.Printf("[multimodal] warnings: %v", extracted.Warnings)
		}
	}

	log.Printf("[scan] length=%d findings=%d action=%s scanMs=%d mlScore=%.2f mlLabel=%s",
		len(sr.Content), len(findings), action, result.ScanTimeMs, mlScore, mlLabel)

	writeJSON(w, http.StatusOK, result)
}

func handleFeedback(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "POST only")
		return
	}

	var body struct {
		Content      string     `json:"content"`
		Findings     []Finding  `json:"findings"`
		ScanAction   string     `json:"scanAction"`
		ScanScore    float64    `json:"scanScore"`
		CorrectLabel string     `json:"correctLabel"`
		Reason       string     `json:"reason,omitempty"`
		MLScore      float64    `json:"mlScore,omitempty"`
		MLThreat     bool       `json:"mlThreat,omitempty"`
	}
	if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	if body.CorrectLabel == "" {
		writeError(w, http.StatusBadRequest, "correctLabel is required (allow|warn|block|redact)")
		return
	}

	entry := FeedbackEntry{
		ContentHash:  cacheKey(body.Content),
		ContentLen:   len(body.Content),
		Findings:     body.Findings,
		ScanAction:   body.ScanAction,
		ScanScore:    body.ScanScore,
		CorrectLabel: body.CorrectLabel,
		Reason:       body.Reason,
		MLScore:      body.MLScore,
		MLThreat:     body.MLThreat,
	}

	if err := recordFeedback(entry); err != nil {
		log.Printf("[feedback] store error: %v", err)
		writeError(w, http.StatusInternalServerError, "failed to store feedback")
		return
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"status": "ok",
		"stats":  feedbackStatsJSON(),
	})
}

func handleMetrics(w http.ResponseWriter, req *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"totalScans":     totalScans.Load(),
		"totalBlocked":   totalBlocked.Load(),
		"totalFindings":  totalFindings.Load(),
		"uptimeSeconds":  int(time.Since(startTime).Seconds()),
		"feedback":       feedbackStatsJSON(),
		"cache":          scanCache.stats(),
	})
}

func handleReload(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	n, err := registry.reload()
	if err != nil {
		log.Printf("[reload] failed: %v", err)
		writeError(w, http.StatusInternalServerError, "reload failed: "+err.Error())
		return
	}
	scanCache.clear()
	log.Printf("[reload] patterns reloaded (%d patterns)", n)
	writeJSON(w, http.StatusOK, map[string]any{
		"status":   "ok",
		"patterns": n,
	})
}

func handleCacheStats(w http.ResponseWriter, req *http.Request) {
	writeJSON(w, http.StatusOK, scanCache.stats())
}

func handlePatternVersions(w http.ResponseWriter, req *http.Request) {
	switch req.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, map[string]any{
			"versions": registry.listVersions(),
		})
	case http.MethodPost:
		versionStr := req.URL.Query().Get("version")
		if versionStr == "" {
			writeError(w, http.StatusBadRequest, "?version=N is required")
			return
		}
		var version int
		if _, err := fmt.Sscanf(versionStr, "%d", &version); err != nil {
			writeError(w, http.StatusBadRequest, "invalid version number")
			return
		}
		if err := registry.restoreVersion(version); err != nil {
			writeError(w, http.StatusInternalServerError, "restore failed: "+err.Error())
			return
		}
		scanCache.clear()
		log.Printf("[patterns] restored version %d", version)
		writeJSON(w, http.StatusOK, map[string]any{
			"status":  "ok",
			"version": version,
		})
	default:
		writeError(w, http.StatusMethodNotAllowed, "GET or POST only")
	}
}

// ─────────────────────────────────────────────
// Rate limiter (token bucket per IP)
// ─────────────────────────────────────────────

type bucket struct {
        mu       sync.Mutex
        tokens   float64
        lastFill time.Time
}

var (
        buckets   = sync.Map{}
        rateLimit = 100.0 // requests per second per IP
        burstSize = 20.0
)

func rateLimitMiddleware(next http.HandlerFunc) http.HandlerFunc {
        return func(w http.ResponseWriter, req *http.Request) {
                ip := req.RemoteAddr
                if xff := req.Header.Get("X-Forwarded-For"); xff != "" {
                        ip = strings.Split(xff, ",")[0]
                }

                val, _ := buckets.LoadOrStore(ip, &bucket{tokens: burstSize, lastFill: time.Now()})
                b := val.(*bucket)

                b.mu.Lock()
                now := time.Now()
                elapsed := now.Sub(b.lastFill).Seconds()
                b.tokens = math.Min(burstSize, b.tokens+elapsed*rateLimit)
                b.lastFill = now

                if b.tokens < 1 {
                        b.mu.Unlock()
                        w.Header().Set("Retry-After", "1")
                        writeError(w, http.StatusTooManyRequests, "rate limit exceeded")
                        return
                }
                b.tokens--
                b.mu.Unlock()

                next(w, req)
        }
}

// ─────────────────────────────────────────────
// Security headers middleware
// ─────────────────────────────────────────────

func securityHeaders(next http.HandlerFunc) http.HandlerFunc {
        return func(w http.ResponseWriter, req *http.Request) {
                w.Header().Set("X-Content-Type-Options", "nosniff")
                w.Header().Set("X-Frame-Options", "DENY")
                w.Header().Set("X-XSS-Protection", "1; mode=block")
                w.Header().Set("Referrer-Policy", "strict-origin-when-cross-origin")
                w.Header().Set("Cache-Control", "no-store")
                w.Header().Set("Strict-Transport-Security", "max-age=63072000; includeSubDomains; preload")
                next(w, req)
        }
}

// ─────────────────────────────────────────────
// Logging middleware
// ─────────────────────────────────────────────

func loggingMiddleware(next http.HandlerFunc) http.HandlerFunc {
        return func(w http.ResponseWriter, req *http.Request) {
                start := time.Now()
                next(w, req)
                log.Printf("[%s] %s %s %dms", req.Method, req.URL.Path, req.RemoteAddr, time.Since(start).Milliseconds())
        }
}

func scannerTLSConfig() (*tls.Config, error) {
        cfg := &tls.Config{
                MinVersion: tls.VersionTLS12,
        }
        caPath := strings.TrimSpace(os.Getenv("SCANNER_TLS_CLIENT_CA_FILE"))
        if caPath == "" {
                return cfg, nil
        }
        pemData, err := os.ReadFile(caPath)
        if err != nil {
                return nil, fmt.Errorf("read SCANNER_TLS_CLIENT_CA_FILE: %w", err)
        }
        pool := x509.NewCertPool()
        if !pool.AppendCertsFromPEM(pemData) {
                return nil, fmt.Errorf("SCANNER_TLS_CLIENT_CA_FILE: no certificates parsed")
        }
        cfg.ClientAuth = tls.RequireAndVerifyClientCert
        cfg.ClientCAs = pool
        return cfg, nil
}

func chain(h http.HandlerFunc, middlewares ...func(http.HandlerFunc) http.HandlerFunc) http.HandlerFunc {
        for i := len(middlewares) - 1; i >= 0; i-- {
                h = middlewares[i](h)
        }
        return h
}

// ─────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────

func main() {
        log.SetFlags(log.LstdFlags | log.Lmicroseconds)
        log.Println("[boot] Quamin Security Scanner starting...")

        initSigningKey()

	// Load patterns from file (if configured) or fall back to hardcoded
	patternsFile := os.Getenv("SCANNER_PATTERNS_FILE")
	if patternsFile != "" {
		log.Printf("[boot] Loading patterns from %s", patternsFile)
		if err := registry.loadJSON(patternsFile); err != nil {
			log.Printf("[boot] Failed to load patterns file: %v — falling back to built-in", err)
			registerPIIPatterns()
			registerInjectionPatterns()
			registerSafetyPatterns()
		}
	} else {
		registerPIIPatterns()
		registerInjectionPatterns()
		registerSafetyPatterns()
	}

	log.Printf("[boot] Loaded %d threat patterns", registry.count())

	initMLClient()
	initCacheJanitor()
	initScanWorkers()
	initFeedbackStore()

        port := os.Getenv("SCANNER_PORT")
        if port == "" {
                port = "8085"
        }

        // Auth: HMAC required unless SCANNER_DEV_MODE=true is explicitly set
        // Default is secure (auth required). Set SCANNER_DEV_MODE=true to disable HMAC.
        if os.Getenv("SCANNER_DEV_MODE") != "true" {
                log.Println("[boot] HMAC auth enabled (set SCANNER_DEV_MODE=true to disable)")
        } else {
                log.Println("[boot] ⚠ HMAC auth DISABLED — dev mode active")
        }

        initTracing()
        mux := http.NewServeMux()

        // Wrap entire mux with tracing middleware when enabled
        var handler http.Handler = mux
        handler = tracingMiddleware(handler)

        scanChain := []func(http.HandlerFunc) http.HandlerFunc{
                authMiddleware,
                securityHeaders,
                loggingMiddleware,
                rateLimitMiddleware,
        }

        mux.HandleFunc("/scan", chain(handleScan, scanChain...))
        mux.HandleFunc("/scan/batch", chain(handleBatchScan, scanChain...))
        mux.HandleFunc("/health", chain(handleHealth, securityHeaders, loggingMiddleware))
        mux.HandleFunc("/metrics", chain(handleMetrics, securityHeaders, loggingMiddleware))
        mux.HandleFunc("/patterns", chain(handlePatterns, securityHeaders, loggingMiddleware))
        mux.HandleFunc("/scan/multimodal", chain(handleMultimodalScan, scanChain...))
        mux.HandleFunc("/feedback", chain(handleFeedback, authMiddleware, securityHeaders, loggingMiddleware))
        mux.HandleFunc("/reload", chain(handleReload, authMiddleware, securityHeaders, loggingMiddleware))
        mux.HandleFunc("/cache", chain(handleCacheStats, securityHeaders, loggingMiddleware))
        mux.HandleFunc("/patterns/versions", chain(handlePatternVersions, authMiddleware, securityHeaders, loggingMiddleware))

        srv := &http.Server{
                Addr:         fmt.Sprintf(":%s", port),
                Handler:      handler,
                ReadTimeout:  15 * time.Second,
                WriteTimeout: 15 * time.Second,
                IdleTimeout:  60 * time.Second,
        }

        go func() {
                tlsCert := strings.TrimSpace(os.Getenv("SCANNER_TLS_CERT_FILE"))
                tlsKey := strings.TrimSpace(os.Getenv("SCANNER_TLS_KEY_FILE"))
                if tlsCert != "" && tlsKey != "" {
                        tlsCfg, err := scannerTLSConfig()
                        if err != nil {
                                log.Fatalf("[fatal] TLS: %v", err)
                        }
                        srv.TLSConfig = tlsCfg
                        log.Printf("[boot] Listening with TLS on :%s (mtls=%v, dev_mode=%s)",
                                port, tlsCfg.ClientAuth == tls.RequireAndVerifyClientCert, os.Getenv("SCANNER_DEV_MODE"))
                        if err := srv.ListenAndServeTLS(tlsCert, tlsKey); err != nil && err != http.ErrServerClosed {
                                log.Fatalf("[fatal] %v", err)
                        }
                } else {
                        log.Printf("[boot] Listening on :%s (dev_mode=%s)", port, os.Getenv("SCANNER_DEV_MODE"))
                        if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
                                log.Fatalf("[fatal] %v", err)
                        }
                }
        }()

        // Graceful shutdown
        quit := make(chan os.Signal, 1)
        signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)
        <-quit
        log.Println("[shutdown] received signal, shutting down...")
        ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
        defer cancel()
        if err := srv.Shutdown(ctx); err != nil {
                log.Fatalf("[shutdown] forced: %v", err)
        }
        log.Println("[shutdown] server stopped cleanly")
}
