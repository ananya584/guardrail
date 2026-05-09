package pricing

import (
	"math"
	"strings"
)

// ModelInfo holds pricing per 1M tokens.
type ModelInfo struct {
	Provider    string  `json:"provider"`
	InputCost   float64 `json:"inputCostPer1M"`
	OutputCost  float64 `json:"outputCostPer1M"`
}

var models = []struct {
	prefix  string
	info    ModelInfo
}{
	// ── OpenAI ──────────────────────────────────────────────
	{"gpt-5-mini",                    ModelInfo{"openai",    0.80,   3.20}},
	{"gpt-5",                         ModelInfo{"openai",    7.50,  30.00}},
	{"gpt-4.5",                       ModelInfo{"openai",   10.00,  40.00}},
	{"gpt-4o-mini",                   ModelInfo{"openai",    0.15,   0.60}},
	{"gpt-4o",                        ModelInfo{"openai",    2.50,  10.00}},
	{"gpt-4-turbo",                   ModelInfo{"openai",   10.00,  30.00}},
	{"gpt-4",                         ModelInfo{"openai",   30.00,  60.00}},
	{"o4-mini",                       ModelInfo{"openai",    1.10,   4.40}},
	{"o4",                            ModelInfo{"openai",    5.00,  20.00}},
	{"o3-mini",                       ModelInfo{"openai",    1.10,   4.40}},
	{"o3",                            ModelInfo{"openai",   10.00,  40.00}},
	{"o1-mini",                       ModelInfo{"openai",    3.00,  12.00}},
	{"o1",                            ModelInfo{"openai",   15.00,  60.00}},
	{"dall-e",                        ModelInfo{"openai",    0.00,   0.04}},
	{"whisper",                       ModelInfo{"openai",    0.006,  0.006}},
	{"tts-1",                         ModelInfo{"openai",   15.00,  15.00}},
	{"embedding",                     ModelInfo{"openai",    0.02,   0.02}},

	// ── Anthropic ───────────────────────────────────────────
	{"claude-opus-4",                 ModelInfo{"anthropic", 15.00,  75.00}},
	{"claude-sonnet-4",               ModelInfo{"anthropic",  3.00,  15.00}},
	{"claude-3-opus",                 ModelInfo{"anthropic", 15.00,  75.00}},
	{"claude-3-sonnet",               ModelInfo{"anthropic",  3.00,  15.00}},
	{"claude-3-5-sonnet",             ModelInfo{"anthropic",  3.00,  15.00}},
	{"claude-3-haiku",                ModelInfo{"anthropic",  0.25,   1.25}},
	{"claude-3-5-haiku",              ModelInfo{"anthropic",  0.80,   4.00}},
	{"claude-haiku-3-5",              ModelInfo{"anthropic",  0.80,   4.00}},

	// ── Google Gemini ───────────────────────────────────────
	{"gemini-2.5-pro",                ModelInfo{"gemini",    1.25,  10.00}},
	{"gemini-2.5-flash",              ModelInfo{"gemini",    0.15,   0.60}},
	{"gemini-2.0-flash",              ModelInfo{"gemini",    0.10,   0.40}},
	{"gemini-1.5-pro",                ModelInfo{"gemini",    3.50,  10.50}},
	{"gemini-1.5-flash",              ModelInfo{"gemini",    0.35,   1.05}},
	{"gemini-1.0-pro",                ModelInfo{"gemini",    0.50,   1.50}},

	// ── Groq-hosted (open models) ──────────────────────────
	{"llama-4-maverick",              ModelInfo{"groq",      0.50,   0.50}},
	{"llama-4-scout",                 ModelInfo{"groq",      0.30,   0.30}},
	{"llama-3.3-70b",                 ModelInfo{"groq",      0.59,   0.79}},
	{"llama-3.2-90b",                 ModelInfo{"groq",      0.90,   0.90}},
	{"llama-3.2-11b",                 ModelInfo{"groq",      0.18,   0.18}},
	{"llama-3.1-8b",                  ModelInfo{"groq",      0.05,   0.08}},
	{"llama-3.1-70b",                 ModelInfo{"groq",      0.59,   0.79}},
	{"llama-3.1-405b",                ModelInfo{"groq",      2.50,   2.50}},
	{"mixtral-8x7b",                  ModelInfo{"groq",      0.24,   0.24}},
	{"gemma2-9b",                     ModelInfo{"groq",      0.20,   0.20}},

	// ── Mistral ─────────────────────────────────────────────
	{"mistral-large",                 ModelInfo{"mistral",   3.00,   9.00}},
	{"mistral-small",                 ModelInfo{"mistral",   0.10,   0.30}},
	{"mixtral-8x22b",                 ModelInfo{"mistral",   2.00,   6.00}},
	{"codestral",                     ModelInfo{"mistral",   1.00,   3.00}},
	{"ministral-3b",                  ModelInfo{"mistral",   0.04,   0.04}},

	// ── xAI Grok ────────────────────────────────────────────
	{"grok-3",                        ModelInfo{"xai",       3.00,  15.00}},
	{"grok-3-mini",                   ModelInfo{"xai",       0.50,   2.50}},
	{"grok-2",                        ModelInfo{"xai",       1.00,   5.00}},

	// ── Cohere ──────────────────────────────────────────────
	{"command-r-plus",                ModelInfo{"cohere",    3.00,  15.00}},
	{"command-r",                     ModelInfo{"cohere",    0.50,   1.50}},
	{"command",                       ModelInfo{"cohere",    1.00,   2.00}},
	{"command-light",                 ModelInfo{"cohere",    0.30,   0.60}},

	// ── Amazon Bedrock ──────────────────────────────────────
	{"amazon.nova",                   ModelInfo{"bedrock",   0.80,   3.20}},
	{"amazon.titan",                  ModelInfo{"bedrock",   0.30,   0.80}},

	// ── DeepSeek ────────────────────────────────────────────
	{"deepseek-chat",                 ModelInfo{"deepseek",  0.27,   1.10}},
	{"deepseek-reasoner",             ModelInfo{"deepseek",  0.55,   2.19}},
	{"deepseek-coder",                ModelInfo{"deepseek",  0.14,   0.28}},
}

// Cache for fast lookup
var lookup []struct {
	prefix string
	info   ModelInfo
}

func init() {
	lookup = models
}

// Lookup finds pricing info for a given model name using prefix matching.
// Returns nil if no match found.
func Lookup(modelName string) *ModelInfo {
	name := strings.ToLower(strings.TrimSpace(modelName))
	for _, m := range lookup {
		if strings.HasPrefix(name, m.prefix) {
			return &m.info
		}
	}
	return nil
}

// CalculateCost returns the total cost in USD for the given model and token usage.
func CalculateCost(modelName string, promptTokens, completionTokens int) float64 {
	info := Lookup(modelName)
	if info == nil {
		return 0
	}
	promptCost := float64(promptTokens) / 1_000_000 * info.InputCost
	completionCost := float64(completionTokens) / 1_000_000 * info.OutputCost
	return math.Round((promptCost+completionCost)*1_000_000) / 1_000_000
}

// AllModels returns all known models with pricing.
func AllModels() map[string]ModelInfo {
	out := make(map[string]ModelInfo, len(lookup))
	for _, m := range lookup {
		out[m.prefix] = m.info
	}
	return out
}

// DetectProvider returns the most likely provider for a given model name
// based on known pricing entries.
func DetectProvider(modelName string) string {
	info := Lookup(modelName)
	if info == nil {
		return ""
	}
	return info.Provider
}
