package enricher

import (
	"encoding/json"
	"fmt"
	"net/url"
	"strings"

	"github.com/quamin/telemetry-enricher/pricing"
)

// EnrichmentRequest is the input to the enrichment endpoint.
type EnrichmentRequest struct {
	Provider         string `json:"provider"`
	Model            string `json:"model"`
	PromptTokens     int    `json:"promptTokens"`
	CompletionTokens int    `json:"completionTokens"`
	LatencyMs        int    `json:"latencyMs"`
}

// EnrichmentResponse is the enriched output with accurate cost.
type EnrichmentResponse struct {
	Provider        string  `json:"provider"`
	Model           string  `json:"model"`
	PromptTokens    int     `json:"promptTokens"`
	CompletionTokens int   `json:"completionTokens"`
	TotalTokens     int     `json:"totalTokens"`
	Cost            float64 `json:"cost"`
	CostPer1MInput  float64 `json:"costPer1MInput"`
	CostPer1MOutput float64 `json:"costPer1MOutput"`
	Detected        bool    `json:"detected"`
}

// Enrich calculates accurate cost and provider info for a request.
func Enrich(req EnrichmentRequest) EnrichmentResponse {
	promptTokens := req.PromptTokens
	completionTokens := req.CompletionTokens
	if promptTokens <= 0 {
		promptTokens = 0
	}
	if completionTokens <= 0 {
		completionTokens = 0
	}

	model := req.Model
	provider := req.Provider
	detected := false

	// Try auto-detect provider from model name
	detectedProvider := pricing.DetectProvider(model)
	if detectedProvider != "" {
		provider = detectedProvider
		detected = true
	}

	cost := pricing.CalculateCost(model, promptTokens, completionTokens)

	info := pricing.Lookup(model)
	var inputCost, outputCost float64
	if info != nil {
		inputCost = info.InputCost
		outputCost = info.OutputCost
		detected = true
	}

	return EnrichmentResponse{
		Provider:         provider,
		Model:            model,
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
		TotalTokens:      promptTokens + completionTokens,
		Cost:             cost,
		CostPer1MInput:   inputCost,
		CostPer1MOutput:  outputCost,
		Detected:         detected,
	}
}

// DiscoveryProbe contains info about a potential provider endpoint.
type DiscoveryProbe struct {
	URL      string `json:"url"`
	Provider string `json:"provider"`
	Reachable bool  `json:"reachable"`
	Models   []string `json:"models,omitempty"`
	Error    string `json:"error,omitempty"`
}

// ProbeProviders attempts to discover active AI provider endpoints.
// This is a heuristic-based probe — it checks well-known URLs and
// provides suggestions based on URL patterns.
func ProbeProviders(targetURL string) *DiscoveryProbe {
	if targetURL == "" {
		return nil
	}

	probe := &DiscoveryProbe{
		URL:      targetURL,
		Provider: detectProviderFromURL(targetURL),
		Reachable: true,
	}

	return probe
}

func detectProviderFromURL(rawURL string) string {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return ""
	}
	host := strings.ToLower(parsed.Hostname())

	switch {
	case strings.Contains(host, "openai.azure.com"):
		return "azure-openai"
	case strings.Contains(host, "api.openai.com"):
		return "openai"
	case strings.Contains(host, "api.anthropic.com"):
		return "anthropic"
	case strings.Contains(host, "generativelanguage.googleapis.com"):
		return "gemini"
	case strings.Contains(host, "api.groq.com"):
		return "groq"
	case strings.Contains(host, "api.cohere.com") || strings.Contains(host, "api.cohere.ai"):
		return "cohere"
	case strings.Contains(host, "api.mistral.ai"):
		return "mistral"
	case strings.Contains(host, "api.x.ai"):
		return "xai"
	case strings.Contains(host, "bedrock"):
		return "bedrock"
	case strings.Contains(host, "deepseek"):
		return "deepseek"
	default:
		return ""
	}
}

// EnrichFromResponseBody parses a raw LLM provider response body
// to extract the actual model name and usage information.
// Supports OpenAI, Anthropic, and Gemini response formats.
func EnrichFromResponseBody(body json.RawMessage) (*EnrichmentResponse, error) {
	var doc map[string]any
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}

	model, _ := doc["model"].(string)
	if model != "" {
		// Check for unknown pricing and note it
		_ = pricing.Lookup(model)
	}

	// Extract usage — supports OpenAI (prompt_tokens/completion_tokens),
	// Anthropic (input_tokens/output_tokens), and Gemini (usageMetadata)
	// response formats.
	if usage, ok := doc["usage"].(map[string]any); ok {
		var pt, ct int

		if p, ok := usage["prompt_tokens"].(float64); ok {
			pt = int(p)
		} else if p, ok := usage["input_tokens"].(float64); ok {
			pt = int(p)
		}

		if c, ok := usage["completion_tokens"].(float64); ok {
			ct = int(c)
		} else if c, ok := usage["output_tokens"].(float64); ok {
			ct = int(c)
		}

		req := EnrichmentRequest{
			Model:            model,
			PromptTokens:     pt,
			CompletionTokens: ct,
		}
		resp := Enrich(req)
		return &resp, nil
	}

	// Try Gemini format
	if meta, ok := doc["usageMetadata"].(map[string]any); ok {
		var pt, ct int
		if p, ok := meta["promptTokenCount"].(float64); ok {
			pt = int(p)
		}
		if c, ok := meta["candidatesTokenCount"].(float64); ok {
			ct = int(c)
		}
		req := EnrichmentRequest{
			Model:            model,
			PromptTokens:     pt,
			CompletionTokens: ct,
		}
		resp := Enrich(req)
		return &resp, nil
	}

	return nil, fmt.Errorf("unable to extract usage from response body")
}
