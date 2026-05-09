package enricher

import (
	"encoding/json"
	"testing"
)

func TestEnrichKnownModel(t *testing.T) {
	req := EnrichmentRequest{
		Provider:         "",
		Model:            "gpt-4o",
		PromptTokens:     500,
		CompletionTokens: 200,
		LatencyMs:        320,
	}

	resp := Enrich(req)
	if resp.Cost != 0.00325 {
		t.Errorf("expected cost 0.00325, got %f", resp.Cost)
	}
	if resp.Provider != "openai" {
		t.Errorf("expected provider openai, got %s", resp.Provider)
	}
	if !resp.Detected {
		t.Error("expected detected=true for known model")
	}
}

func TestEnrichUnknownModel(t *testing.T) {
	req := EnrichmentRequest{
		Model:            "my-custom-v1",
		PromptTokens:     100,
		CompletionTokens: 50,
	}

	resp := Enrich(req)
	if resp.Cost != 0 {
		t.Errorf("expected cost 0 for unknown model, got %f", resp.Cost)
	}
	if resp.Detected {
		t.Error("expected detected=false for unknown model")
	}
}

func TestEnrichZeroTokens(t *testing.T) {
	req := EnrichmentRequest{
		Model: "gpt-4o",
	}
	resp := Enrich(req)
	if resp.PromptTokens != 0 || resp.CompletionTokens != 0 {
		t.Error("expected zero tokens when not provided")
	}
	if resp.Cost != 0 {
		t.Errorf("expected zero cost with zero tokens")
	}
}

func TestEnrichFromOpenAIResponse(t *testing.T) {
	body := json.RawMessage(`{
		"id": "chatcmpl-abc123",
		"model": "gpt-4o-2024-08-06",
		"usage": {
			"prompt_tokens": 450,
			"completion_tokens": 180,
			"total_tokens": 630
		},
		"choices": [{"message": {"content": "hello"}}]
	}`)

	resp, err := EnrichFromResponseBody(body)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.Model != "gpt-4o-2024-08-06" {
		t.Errorf("expected model gpt-4o-2024-08-06, got %s", resp.Model)
	}
	if resp.Provider != "openai" {
		t.Errorf("expected provider openai, got %s", resp.Provider)
	}
	if resp.PromptTokens != 450 || resp.CompletionTokens != 180 {
		t.Errorf("unexpected token counts: %d/%d", resp.PromptTokens, resp.CompletionTokens)
	}
}

func TestEnrichFromAnthropicResponse(t *testing.T) {
	body := json.RawMessage(`{
		"id": "msg_abc123",
		"model": "claude-sonnet-4-20250506",
		"content": [{"type": "text", "text": "hello"}],
		"usage": {
			"input_tokens": 320,
			"output_tokens": 95
		}
	}`)

	resp, err := EnrichFromResponseBody(body)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.Provider != "anthropic" {
		t.Errorf("expected provider anthropic, got %s", resp.Provider)
	}
	if resp.PromptTokens != 320 || resp.CompletionTokens != 95 {
		t.Errorf("unexpected token counts: %d/%d", resp.PromptTokens, resp.CompletionTokens)
	}
}

func TestEnrichFromInvalidResponse(t *testing.T) {
	body := json.RawMessage(`{"foo": "bar"}`)
	_, err := EnrichFromResponseBody(body)
	if err == nil {
		t.Error("expected error for response without usage or model")
	}
}

func TestEnrichFromGeminiResponse(t *testing.T) {
	body := json.RawMessage(`{
		"candidates": [{"content": {"parts": [{"text": "hello"}]}}],
		"usageMetadata": {
			"promptTokenCount": 200,
			"candidatesTokenCount": 80,
			"totalTokenCount": 280
		}
	}`)

	resp, err := EnrichFromResponseBody(body)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.PromptTokens != 200 || resp.CompletionTokens != 80 {
		t.Errorf("unexpected token counts: %d/%d", resp.PromptTokens, resp.CompletionTokens)
	}
}

func TestDetectProviderFromURL(t *testing.T) {
	tests := []struct {
		url      string
		expected string
	}{
		{"https://api.openai.com/v1/chat/completions", "openai"},
		{"https://api.anthropic.com/v1/messages", "anthropic"},
		{"https://generativelanguage.googleapis.com/v1/models", "gemini"},
		{"https://api.groq.com/openai/v1/chat/completions", "groq"},
		{"https://api.mistral.ai/v1/chat/completions", "mistral"},
		{"https://api.x.ai/v1/chat/completions", "xai"},
		{"https://mycompany.openai.azure.com/openai/deployments/gpt-4/chat", "azure-openai"},
		{"https://bedrock.us-east-1.amazonaws.com", "bedrock"},
		{"https://api.deepseek.com", "deepseek"},
		{"https://unknown.example.com", ""},
	}

	for _, tc := range tests {
		got := detectProviderFromURL(tc.url)
		if got != tc.expected {
			t.Errorf("detectProviderFromURL(%q) = %q, want %q", tc.url, got, tc.expected)
		}
	}
}
