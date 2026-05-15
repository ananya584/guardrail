package main

import (
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"
)

type MLScanRequest struct {
	Text  string `json:"text"`
	Model string `json:"model,omitempty"`
}

type MLScanResult struct {
	Score    float64 `json:"score"`
	ClassID  int     `json:"class_id"`
	Label    string  `json:"label"`
}

type mlDetectorClient struct {
	baseURL    string
	httpClient *http.Client
	enabled    bool
}

var mlClient *mlDetectorClient

func initMLClient() {
	url := strings.TrimRight(os.Getenv("PROMPT_SHIELD_ML_URL"), "/")
	if url == "" {
		url = "http://localhost:8097"
	}
	enabled := os.Getenv("PROMPT_SHIELD_ENABLED") != "false"

	transport := &http.Transport{
		TLSClientConfig: &tls.Config{
			MinVersion: tls.VersionTLS12,
		},
	}

	// If using HTTPS, load CA cert for internal TLS verification
	if strings.HasPrefix(url, "https://") {
		caPath := os.Getenv("ML_CA_CERT_FILE")
		if caPath != "" {
			caCert, err := os.ReadFile(caPath)
			if err == nil {
				caPool := x509.NewCertPool()
				if caPool.AppendCertsFromPEM(caCert) {
					transport.TLSClientConfig.RootCAs = caPool
					log.Printf("[ml] Internal CA loaded from %s", caPath)
				}
			}
		}
		// Also load client cert for mTLS if configured
		certFile := os.Getenv("ML_CLIENT_CERT_FILE")
		keyFile := os.Getenv("ML_CLIENT_KEY_FILE")
		if certFile != "" && keyFile != "" {
			cert, err := tls.LoadX509KeyPair(certFile, keyFile)
			if err == nil {
				transport.TLSClientConfig.Certificates = []tls.Certificate{cert}
				log.Println("[ml] mTLS client cert loaded")
			}
		}
		// Allow overriding InsecureSkipVerify (not recommended in production)
		if os.Getenv("ML_TLS_INSECURE") == "true" {
			transport.TLSClientConfig.InsecureSkipVerify = true
			log.Println("[ml] ⚠ TLS verify disabled (ML_TLS_INSECURE=true)")
		}
	}

	mlClient = &mlDetectorClient{
		baseURL: url,
		httpClient: &http.Client{
			Timeout:   2 * time.Second,
			Transport: transport,
		},
		enabled: enabled,
	}
	if enabled {
		log.Printf("[ml] Prompt Shield ML enabled, endpoint: %s", url)
	} else {
		log.Println("[ml] Prompt Shield ML disabled (set PROMPT_SHIELD_ENABLED=true to enable)")
	}
}

func (c *mlDetectorClient) detect(content string) (*MLScanResult, error) {
	if !c.enabled {
		return &MLScanResult{Score: 0, ClassID: 0, Label: "disabled"}, nil
	}

	body := MLScanRequest{Text: content, Model: "default"}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("marshal: %w", err)
	}

	req, err := http.NewRequest("POST", c.baseURL+"/api/analyze", bytes.NewReader(payload))
	if err != nil {
		return nil, fmt.Errorf("new request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("status %d", resp.StatusCode)
	}

	var result MLScanResult
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, fmt.Errorf("decode: %w", err)
	}
	return &result, nil
}

func computeMLAdjustedScore(regexFindings []Finding, mlScore float64) (float64, string) {
	regexScore := computeScore(regexFindings)
	combined := 1 - (1-regexScore)*(1-mlScore)
	if combined > 1 {
		combined = 1
	}
	return combined, mlScoreToString(mlScore)
}

func mlScoreToString(score float64) string {
	switch {
	case score >= 0.8:
		return "critical"
	case score >= 0.6:
		return "high"
	case score >= 0.4:
		return "medium"
	case score > 0:
		return "low"
	default:
		return "none"
	}
}
