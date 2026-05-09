package pricing

import (
	"testing"
)

func TestLookupExact(t *testing.T) {
	info := Lookup("gpt-4o")
	if info == nil {
		t.Fatal("expected gpt-4o to be found")
	}
	if info.Provider != "openai" {
		t.Errorf("expected provider openai, got %s", info.Provider)
	}
	if info.InputCost != 2.50 {
		t.Errorf("expected input cost 2.50, got %f", info.InputCost)
	}
}

func TestLookupPrefix(t *testing.T) {
	info := Lookup("gpt-4o-2024-08-06")
	if info == nil {
		t.Fatal("expected gpt-4o-2024-08-06 to match gpt-4o prefix")
	}
	if info.Provider != "openai" {
		t.Errorf("expected provider openai, got %s", info.Provider)
	}
}

func TestLookupUnknown(t *testing.T) {
	info := Lookup("my-custom-model-v1")
	if info != nil {
		t.Errorf("expected nil for unknown model, got %v", info)
	}
}

func TestCalculateCost(t *testing.T) {
	tests := []struct {
		model            string
		prompt, complete int
		expected         float64
	}{
		{"gpt-4o", 500, 200, 0.00325},  // (500/1M * 2.50) + (200/1M * 10.00) = 0.00125 + 0.002 = 0.00325
		{"gpt-4o-mini", 1000, 500, 0.00045}, // (1000/1M * 0.15) + (500/1M * 0.60) = 0.00015 + 0.00030 = 0.00045
		{"claude-sonnet-4", 1000, 300, 0.00750}, // (1000/1M * 3.00) + (300/1M * 15.00) = 0.003 + 0.0045 = 0.0075
		{"unknown-model", 100, 100, 0},
	}

	for _, tc := range tests {
		got := CalculateCost(tc.model, tc.prompt, tc.complete)
		if got != tc.expected {
			t.Errorf("CalculateCost(%q, %d, %d) = %f, want %f", tc.model, tc.prompt, tc.complete, got, tc.expected)
		}
	}
}

func TestDetectProvider(t *testing.T) {
	tests := []struct {
		model    string
		expected string
	}{
		{"gpt-5", "openai"},
		{"claude-sonnet-4", "anthropic"},
		{"gemini-2.5-pro", "gemini"},
		{"llama-4-maverick", "groq"},
		{"mistral-large", "mistral"},
		{"grok-3", "xai"},
		{"unknown", ""},
	}

	for _, tc := range tests {
		got := DetectProvider(tc.model)
		if got != tc.expected {
			t.Errorf("DetectProvider(%q) = %q, want %q", tc.model, got, tc.expected)
		}
	}
}

func TestAllModels(t *testing.T) {
	models := AllModels()
	if len(models) == 0 {
		t.Fatal("AllModels returned empty map")
	}
	if _, ok := models["gpt-4o"]; !ok {
		t.Error("expected gpt-4o in AllModels")
	}
}
