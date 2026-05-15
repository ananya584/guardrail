package main

import (
	"bytes"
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
	mlClient = &mlDetectorClient{
		baseURL: url,
		httpClient: &http.Client{
			Timeout: 2 * time.Second,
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
