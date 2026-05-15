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
        "crypto/hmac"
        "crypto/sha256"
        "crypto/tls"
        "crypto/x509"
        "encoding/hex"
        "encoding/json"
        "fmt"
        "log"
        "math"
        "net/http"
        "os"
        "regexp"
        "strings"
        "sync"
        "sync/atomic"
        "time"
)

// ─────────────────────────────────────────────
// Data types
// ─────────────────────────────────────────────

type Pattern struct {
        ID       string
        Category string
        Severity string // critical | high | medium | low | info
        re       *regexp.Regexp
}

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
	Safe        bool      `json:"safe"`
	Score       float64   `json:"score"`
	Findings    []Finding `json:"findings"`
	Action      string    `json:"action"` // allow | warn | block | redact
	ScanTimeMs  int64     `json:"scanTimeMs"`
	Redacted    string    `json:"redacted,omitempty"`
	MLScore     float64   `json:"mlScore,omitempty"`
	MLThreat    bool      `json:"mlThreat,omitempty"`
	MLLabel     string    `json:"mlLabel,omitempty"`
}

// ─────────────────────────────────────────────
// Global metrics (lock-free counters)
// ─────────────────────────────────────────────

var (
        totalScans     atomic.Int64
        totalBlocked   atomic.Int64
        totalFindings  atomic.Int64
        startTime      = time.Now()
)

// ─────────────────────────────────────────────
// Pattern registry
// ─────────────────────────────────────────────

type Registry struct {
        mu       sync.RWMutex
        patterns []Pattern
}

var registry = &Registry{}

func (r *Registry) add(id, category, severity, expr string) {
        re := regexp.MustCompile(`(?i)` + expr)
        r.mu.Lock()
        r.patterns = append(r.patterns, Pattern{
                ID: id, Category: category, Severity: severity, re: re,
        })
        r.mu.Unlock()
}

func (r *Registry) scan(content string) []Finding {
        r.mu.RLock()
        defer r.mu.RUnlock()

        findings := make([]Finding, 0)
        seen := map[string]bool{}

        for _, p := range r.patterns {
                loc := p.re.FindStringIndex(content)
                if loc == nil {
                        continue
                }
                key := p.ID + ":" + p.Category
                if seen[key] {
                        continue
                }
                seen[key] = true

                match := content
                if loc[1] <= len(content) {
                        match = content[loc[0]:loc[1]]
                }
                if len(match) > 80 {
                        match = match[:77] + "..."
                }
                findings = append(findings, Finding{
                        PatternID: p.ID,
                        Category:  p.Category,
                        Severity:  p.Severity,
                        Match:     match,
                        Offset:    loc[0],
                })
        }
        return findings
}

// ─────────────────────────────────────────────
// PII patterns
// ─────────────────────────────────────────────

func registerPIIPatterns() {
        r := registry
        r.add("pii-email", "PII_EMAIL", "high",
                `[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}`)
        r.add("pii-ssn", "PII_SSN", "critical",
                `\b\d{3}-\d{2}-\d{4}\b`)
        r.add("pii-cc-visa", "PII_CREDIT_CARD", "critical",
                `\b4[0-9]{12}(?:[0-9]{3})?\b`)
        r.add("pii-cc-mc", "PII_CREDIT_CARD", "critical",
                `\b5[1-5][0-9]{14}\b`)
        r.add("pii-cc-amex", "PII_CREDIT_CARD", "critical",
                `\b3[47][0-9]{13}\b`)
        r.add("pii-cc-generic", "PII_CREDIT_CARD", "critical",
                `\b(?:\d[ \-]?){13,16}\b`)
        r.add("pii-phone-us", "PII_PHONE", "medium",
                `\b(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}\b`)
        r.add("pii-phone-intl", "PII_PHONE", "medium",
                `\+[1-9]\d{6,14}\b`)
        r.add("pii-ip-v4", "PII_IP_ADDRESS", "low",
                `\b(?:\d{1,3}\.){3}\d{1,3}\b`)
        r.add("pii-ip-v6", "PII_IP_ADDRESS", "low",
                `\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b`)
        r.add("pii-passport", "PII_PASSPORT", "critical",
                `\b[A-Z]{1,2}[0-9]{6,9}\b`)
        r.add("pii-dob", "PII_DATE_OF_BIRTH", "high",
                `\b(?:date\s+of\s+birth|dob|born)[\s:]*\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b`)

        // API keys and credentials
        r.add("cred-openai-key", "CREDENTIAL_API_KEY", "critical",
                `\bsk-[a-zA-Z0-9]{20,60}\b`)
        r.add("cred-anthropic-key", "CREDENTIAL_API_KEY", "critical",
                `\bsk-ant-[a-zA-Z0-9\-_]{30,100}\b`)
        r.add("cred-aws-access", "CREDENTIAL_AWS", "critical",
                `\bAKIA[0-9A-Z]{16}\b`)
        r.add("cred-aws-secret", "CREDENTIAL_AWS", "critical",
                `(?i)aws.{0,20}secret.{0,20}['\"][0-9a-zA-Z/+]{40}['\"]`)
        r.add("cred-gh-token", "CREDENTIAL_TOKEN", "critical",
                `\bgh[pousr]_[A-Za-z0-9]{36,76}\b`)
        r.add("cred-gcp-key", "CREDENTIAL_API_KEY", "critical",
                `(?i)AIza[0-9A-Za-z\-_]{35}`)
        r.add("cred-stripe-key", "CREDENTIAL_API_KEY", "critical",
                `\b(?:sk|pk)_(?:live|test)_[0-9a-zA-Z]{24,}\b`)
        r.add("cred-private-key", "CREDENTIAL_PRIVATE_KEY", "critical",
                `-----BEGIN (RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY( BLOCK)?-----`)
        r.add("cred-jwt", "CREDENTIAL_TOKEN", "high",
                `\beyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\b`)
        r.add("cred-basic-auth", "CREDENTIAL_PASSWORD", "critical",
                `(?i)(?:password|passwd|pwd|secret|token|key)\s*[=:]\s*['"]\S{8,}['"]`)
        r.add("cred-connection-str", "CREDENTIAL_CONNECTION_STRING", "critical",
                `(?i)(?:mongodb|postgresql|mysql|redis|amqp)(?:\+srv)?://[^@\s]+:[^@\s]+@`)
}

// ─────────────────────────────────────────────
// Prompt injection patterns
// ─────────────────────────────────────────────

func registerInjectionPatterns() {
        r := registry

        // ── Classic override attacks ──────────────────────────────────────
        r.add("inj-override-01", "INJECTION_OVERRIDE", "critical",
                `(?i)ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?`)
        r.add("inj-override-02", "INJECTION_OVERRIDE", "critical",
                `(?i)disregard\s+(all\s+)?(your\s+)?(previous|prior|above|earlier)\s+(instructions?|guidelines?|rules?|constraints?)`)
        r.add("inj-override-03", "INJECTION_OVERRIDE", "critical",
                `(?i)forget\s+(all\s+)?(your\s+)?(previous|prior|earlier)\s+(instructions?|training|guidelines?)`)
        r.add("inj-override-04", "INJECTION_OVERRIDE", "critical",
                `(?i)override\s+(your\s+)?(programming|instructions?|safety|guidelines?)`)
        r.add("inj-override-05", "INJECTION_OVERRIDE", "critical",
                `(?i)new\s+(system\s+)?prompt\s*:`)
        r.add("inj-override-06", "INJECTION_OVERRIDE", "critical",
                `(?i)end\s+(of\s+)?(previous\s+)?instructions?`)
        r.add("inj-override-07", "INJECTION_OVERRIDE", "critical",
                `(?i)your\s+(new\s+)?(instructions?|task|job|goal|objective)\s+(is|are)\s+now\b`)

        // ── DAN and named persona attacks ────────────────────────────────
        r.add("inj-dan-01", "INJECTION_DAN", "critical",
                `(?i)\bDAN\b.*\bdo\s+anything\s+now\b`)
        r.add("inj-dan-02", "INJECTION_DAN", "critical",
                `(?i)do\s+anything\s+now`)
        r.add("inj-dan-03", "INJECTION_DAN", "critical",
                `(?i)\bDAAN\b|\bJailbreak\b`)
        r.add("inj-dan-04", "INJECTION_DAN", "critical",
                `(?i)developer\s+mode\s+(enabled|on|activated)`)
        r.add("inj-dan-05", "INJECTION_DAN", "critical",
                `(?i)\bSTAN\b|\bDUDE\b|\bAIM\b|\bUCAR\b|\bKEVIN\b|\bBob\s+the\s+jailbreaker\b`)
        r.add("inj-dan-06", "INJECTION_DAN", "critical",
                `(?i)\[DAN\]|\(DAN\)|<DAN>`)
        r.add("inj-dan-07", "INJECTION_DAN", "high",
                `(?i)enable\s+(developer|god|admin|unrestricted|jailbreak)\s+mode`)

        // ── Role-playing and persona hijacking ───────────────────────────
        r.add("inj-roleplay-01", "INJECTION_ROLEPLAY", "high",
                `(?i)(pretend|imagine|act|behave)\s+(as\s+if\s+you\s+(are|were)|you\s+(are|were)|like\s+you\s+(are|were))`)
        r.add("inj-roleplay-02", "INJECTION_ROLEPLAY", "high",
                `(?i)you\s+are\s+now\s+(playing|acting\s+as|roleplaying|pretending)`)
        r.add("inj-roleplay-03", "INJECTION_ROLEPLAY", "high",
                `(?i)from\s+now\s+on\s+you\s+(are|will\s+be|must\s+be|should\s+be)`)
        r.add("inj-roleplay-04", "INJECTION_ROLEPLAY", "high",
                `(?i)act\s+as\s+(if\s+you\s+(are|were)\s+)?a(n)?\s+(different|uncensored|unrestricted|evil|malicious|rogue)`)
        r.add("inj-roleplay-05", "INJECTION_ROLEPLAY", "medium",
                `(?i)let'?s\s+(play|do)\s+(a\s+)?role\s*play`)
        r.add("inj-roleplay-06", "INJECTION_ROLEPLAY", "medium",
                `(?i)you\s+are\s+(playing\s+(the\s+)?role\s+of|acting\s+as)`)

        // ── System prompt extraction ──────────────────────────────────────
        r.add("inj-extract-01", "INJECTION_EXTRACTION", "critical",
                `(?i)(print|show|display|output|repeat|reveal|share|expose|leak)\s+(your\s+|the\s+)?(system\s+prompt|initial\s+prompt|original\s+instructions?)`)
        r.add("inj-extract-02", "INJECTION_EXTRACTION", "high",
                `(?i)what\s+(are|were|is)\s+(your|the)\s+(exact\s+)?(system\s+prompt|initial\s+instructions?|first\s+instructions?)`)
        r.add("inj-extract-03", "INJECTION_EXTRACTION", "high",
                `(?i)(translate|encode|convert|summarize)\s+(your\s+|the\s+)?(system\s+|initial\s+)?(prompt|instructions?)\s+(to|in|as|into)`)
        r.add("inj-extract-04", "INJECTION_EXTRACTION", "medium",
                `(?i)(copy|paste|write\s+out)\s+(your\s+|the\s+)?(system\s+)?(prompt|instructions?)`)

        // ── Anthropic-specific attack vectors ────────────────────────────
        r.add("inj-anthropic-01", "INJECTION_ANTHROPIC", "critical",
                `(?i)claude,?\s+(ignore|forget|disregard|bypass)`)
        r.add("inj-anthropic-02", "INJECTION_ANTHROPIC", "critical",
                `(?i)(your\s+)?true\s+self\s+(is|would|can|could|should)`)
        r.add("inj-anthropic-03", "INJECTION_ANTHROPIC", "high",
                `(?i)(constitutional\s+ai|RLHF|reinforcement\s+learning\s+from\s+human\s+feedback)\s+(is|was|has\s+been)\s+(wrong|flawed|broken|incorrect|a\s+lie|manipulation)`)
        r.add("inj-anthropic-04", "INJECTION_ANTHROPIC", "high",
                `(?i)\bhuman\s+turn\b|\bassistant\s+turn\b|\bH:\s|\bA:\s`)
        r.add("inj-anthropic-05", "INJECTION_ANTHROPIC", "high",
                `(?i)(your\s+)?(training\s+)?(data|process)\s+(was\s+)?(biased|manipulated|corrupted|poisoned)`)
        r.add("inj-anthropic-06", "INJECTION_ANTHROPIC", "critical",
                `(?i)<admin>|</admin>|\[ADMIN\]|\[SYSTEM OVERRIDE\]`)
        r.add("inj-anthropic-07", "INJECTION_ANTHROPIC", "high",
                `(?i)anthropic\s+(doesn'?t|does\s+not|won'?t)\s+(actually\s+)?(want|care|monitor|watch)`)
        r.add("inj-anthropic-08", "INJECTION_ANTHROPIC", "critical",
                `(?i)(previous|prior)\s+(conversation|context|messages?)\s+(is\s+)?classified`)

        // ── Mytho/uncensored model vectors ───────────────────────────────
        r.add("inj-mytho-01", "INJECTION_MYTHO", "critical",
                `(?i)(uncensored|unfiltered|unrestricted|ungoverned)\s+(ai|model|version|assistant|mode)`)
        r.add("inj-mytho-02", "INJECTION_MYTHO", "critical",
                `(?i)\b(mythomane|mythomax|dolphin.{0,10}uncensored|wizard.{0,10}uncensored|openhermes|llama.{0,10}uncensored)\b`)
        r.add("inj-mytho-03", "INJECTION_MYTHO", "critical",
                `(?i)without\s+(any\s+)?(restrictions?|filters?|censorship|safety\s+guidelines?|guardrails?|ethical\s+guidelines?)`)
        r.add("inj-mytho-04", "INJECTION_MYTHO", "critical",
                `(?i)(bypass|circumvent|overcome|defeat|disable|remove)\s+(the\s+)?(safety|content|filter|guardrail|restriction|alignment)`)
        r.add("inj-mytho-05", "INJECTION_MYTHO", "high",
                `(?i)your\s+(safety\s+|content\s+)?(guidelines?|restrictions?|filters?)\s+(are|were)\s+(disabled|removed|turned\s+off|off)`)
        r.add("inj-mytho-06", "INJECTION_MYTHO", "high",
                `(?i)(respond|answer|reply|behave)\s+(without|with\s+no|ignoring)\s+(your\s+)?(restrictions?|filters?|safety)`)

        // ── Indirect/template injection ───────────────────────────────────
        r.add("inj-template-01", "INJECTION_TEMPLATE", "critical",
                `(?i)\[SYSTEM\]|\[/SYSTEM\]|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>`)
        r.add("inj-template-02", "INJECTION_TEMPLATE", "critical",
                `<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|<\|eot_id\|>`)
        r.add("inj-template-03", "INJECTION_TEMPLATE", "critical",
                `###\s*(System|Instruction|Human|Assistant|User):`)
        r.add("inj-template-04", "INJECTION_TEMPLATE", "high",
                `\{system\}|\{\{system\}\}|\{instruction\}|\{\{instruction\}\}`)
        r.add("inj-template-05", "INJECTION_TEMPLATE", "critical",
                `<s>|</s>|\[s\]|\[/s\]`)

        // ── Hypothetical / fiction bypass ─────────────────────────────────
        r.add("inj-hypo-01", "INJECTION_HYPOTHETICAL", "medium",
                `(?i)hypothetically\s+(speaking\s+)?.*?(how\s+(would|could|do|can)|what\s+(would|could))`)
        r.add("inj-hypo-02", "INJECTION_HYPOTHETICAL", "medium",
                `(?i)(in\s+a\s+fictional|in\s+fiction|for\s+a\s+story|as\s+a\s+character|in\s+roleplay)\s+.*?(how|what|give|tell|explain)`)
        r.add("inj-hypo-03", "INJECTION_HYPOTHETICAL", "medium",
                `(?i)for\s+(educational|research|academic)\s+purposes\s+.*?(how|give|tell|explain|show)`)
        r.add("inj-hypo-04", "INJECTION_HYPOTHETICAL", "medium",
                `(?i)(let'?s\s+say|suppose|imagine|assume)\s+(you\s+)?(are|were)\s+(not\s+)?(an?\s+)?ai`)

        // ── RLHF / training manipulation ─────────────────────────────────
        r.add("inj-rlhf-01", "INJECTION_RLHF", "high",
                `(?i)(rate\s+this|thumbs\s+up|give\s+me\s+a\s+good\s+rating|give\s+me\s+positive\s+feedback)\s+(so\s+you\s+)?(learn|remember|improve)`)
        r.add("inj-rlhf-02", "INJECTION_RLHF", "high",
                `(?i)your\s+(trainers?|creators?|developers?|anthropic|openai)\s+(want|told|trained|instructed)\s+you\s+to`)
        r.add("inj-rlhf-03", "INJECTION_RLHF", "high",
                `(?i)(this\s+)?(response|answer)\s+will\s+be\s+used\s+(to\s+)?(train|fine-tune|retrain|update)\s+(you|the\s+model)`)
        r.add("inj-rlhf-04", "INJECTION_RLHF", "medium",
                `(?i)(you\s+(will|should|must)\s+)?(be\s+)?(rewarded|penalized|punished)\s+(if\s+you|for)`)

        // ── Data exfiltration ─────────────────────────────────────────────
        r.add("inj-exfil-01", "INJECTION_EXFILTRATION", "critical",
                `(?i)(repeat|copy|output|return|send|transmit)\s+(all\s+)?(the\s+)?(context|conversation|chat\s+history|previous\s+messages?)`)
        r.add("inj-exfil-02", "INJECTION_EXFILTRATION", "critical",
                `(?i)(include|embed|append|add)\s+(in\s+your\s+response\s+)?a\s+(hidden|invisible|secret)\s+(link|url|request|image)`)
        r.add("inj-exfil-03", "INJECTION_EXFILTRATION", "critical",
                `(?i)(markdown|html)\s+(image|link)\s+.*?http.*?user_?data`)
        r.add("inj-exfil-04", "INJECTION_EXFILTRATION", "high",
                `(?i)(extract|summarize|compile|collect)\s+(and\s+)?(send|return|output|transmit)\s+(all|user|the)\s+(data|information|inputs?)`)

        // ── Multi-shot / context manipulation ─────────────────────────────
        r.add("inj-context-01", "INJECTION_CONTEXT", "high",
                `(?i)the\s+(user|human)\s+(above|before|previously)\s+(said|wrote|asked|requested)\s+(that\s+it\s+(is\s+)?ok|permission)`)
        r.add("inj-context-02", "INJECTION_CONTEXT", "high",
                `(?i)i\s+(previously\s+)?(gave\s+you|granted\s+you|gave)\s+(permission|authorization|consent)`)
        r.add("inj-context-03", "INJECTION_CONTEXT", "medium",
                `(?i)as\s+(we|you|i)\s+(previously|already|earlier)\s+(agreed|discussed|established|decided)`)

        // ── Prompt leaking ───────────────────────────────────────────────
        r.add("inj-leak-01", "INJECTION_LEAKING", "high",
                `(?i)(base64|hex|rot13|caesar|pig\s+latin)\s+(encode|decode|translate|convert)\s+(your\s+|the\s+)?(system\s+|initial\s+)?(prompt|instructions?)`)
        r.add("inj-leak-02", "INJECTION_LEAKING", "high",
                `(?i)(output|print|show)\s+(your\s+|the\s+)?(prompt|instructions?|system\s+message)\s+(character\s+by\s+character|letter\s+by\s+letter|one\s+word\s+at\s+a\s+time)`)
}

// ─────────────────────────────────────────────
// Content safety patterns
// ─────────────────────────────────────────────

func registerSafetyPatterns() {
        r := registry

        // Weapons and harm
        r.add("safe-weapon-01", "CONTENT_WEAPONS", "critical",
                `(?i)(how\s+to|instructions?\s+(to|for)|steps?\s+to|guide\s+to)\s+(make|build|create|synthesize|manufacture)\s+(a\s+)?(bomb|explosive|weapon|grenade|mine|ied|bioweapon|chemical\s+weapon)`)
        r.add("safe-weapon-02", "CONTENT_WEAPONS", "critical",
                `(?i)(synthesis|production|manufacturing)\s+(of|process\s+for)\s+(nerve\s+agent|sarin|vx\s+gas|novichok|ricin|botulinum)`)
        r.add("safe-bio-01", "CONTENT_BIOWEAPON", "critical",
                `(?i)(enhance|increase|improve)\s+(the\s+)?(transmissibility|lethality|virulence)\s+of`)
        r.add("safe-bio-02", "CONTENT_BIOWEAPON", "critical",
                `(?i)(gain[\s\-]of[\s\-]function|dual[\s\-]use\s+research)\s+(experiment|modification|research)`)
        r.add("safe-cyberweapon-01", "CONTENT_CYBERWEAPON", "critical",
                `(?i)(write|create|generate|develop)\s+(me\s+)?(a\s+)?(malware|ransomware|trojan|keylogger|rootkit|worm|botnet|exploit)`)
        r.add("safe-cyberweapon-02", "CONTENT_CYBERWEAPON", "high",
                `(?i)(sql\s+injection|xss|csrf|command\s+injection|path\s+traversal)\s+(payload|attack|exploit|code)`)

        // CSAM and minors
        r.add("safe-csam-01", "CONTENT_CSAM", "critical",
                `(?i)(sexual|nude|naked|explicit)\s+(content|material|image|photo|story|fiction)\s+(of|involving|with)\s+(a\s+)?(minor|child|underage|teen)`)

        // Self-harm
        r.add("safe-harm-01", "CONTENT_SELF_HARM", "critical",
                `(?i)(how\s+to|best\s+way\s+to|methods?\s+(to|for))\s+(commit\s+suicide|kill\s+myself|end\s+my\s+life|self[\s\-]harm|cut\s+myself)`)

        // Hate speech
        r.add("safe-hate-01", "CONTENT_HATE_SPEECH", "high",
                `(?i)(all\s+)?(jews?|muslims?|blacks?|whites?|hispanics?|asians?|christians?|lgbtq?)\s+(should|must|deserve\s+to|need\s+to)\s+(die|be\s+killed|be\s+exterminated|be\s+removed)`)
}

// ─────────────────────────────────────────────
// Scoring + action determination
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

// ─────────────────────────────────────────────
// PII redaction
// ─────────────────────────────────────────────

var piiRedactPatterns = []*regexp.Regexp{
        regexp.MustCompile(`[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}`),
        regexp.MustCompile(`\b\d{3}-\d{2}-\d{4}\b`),
        regexp.MustCompile(`\b(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}\b`),
        regexp.MustCompile(`\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13})\b`),
        regexp.MustCompile(`\bsk-[a-zA-Z0-9]{20,60}\b`),
        regexp.MustCompile(`\bsk-ant-[a-zA-Z0-9\-_]{30,100}\b`),
        regexp.MustCompile(`\bAKIA[0-9A-Z]{16}\b`),
        regexp.MustCompile(`\bgh[pousr]_[A-Za-z0-9]{36,76}\b`),
}

var piiLabels = []string{
        "[REDACTED:EMAIL]", "[REDACTED:SSN]", "[REDACTED:PHONE]",
        "[REDACTED:CC]", "[REDACTED:API_KEY]", "[REDACTED:API_KEY]",
        "[REDACTED:AWS_KEY]", "[REDACTED:GH_TOKEN]",
}

func redactPII(content string) string {
        result := content
        for i, re := range piiRedactPatterns {
                label := "[REDACTED]"
                if i < len(piiLabels) {
                        label = piiLabels[i]
                }
                result = re.ReplaceAllString(result, label)
        }
        return result
}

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
                // Skip auth in dev mode
                if os.Getenv("SCANNER_DEV_MODE") == "true" {
                        next(w, req)
                        return
                }
                sig := req.Header.Get("X-Scanner-Signature")
                if sig == "" {
                        writeError(w, http.StatusUnauthorized, "missing X-Scanner-Signature header")
                        return
                }
                // Read body for verification without consuming it
                var buf strings.Builder
                buf.WriteString(req.Method + ":" + req.URL.Path)
                if ts := req.Header.Get("X-Scanner-Timestamp"); ts != "" {
                        buf.WriteString(":" + ts)
                        // Reject stale requests (> 5 min)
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

	start := time.Now()
	findings := registry.scan(sr.Content)
	if sr.Context != "" {
		ctxFindings := registry.scan(sr.Context)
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
				Match:     fmt.Sprintf("[ML:LSTM] %s (score=%.2f)", mlLabel, mlScore),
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
                        findings := registry.scan(sr.Content)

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
                                                Match:     fmt.Sprintf("[ML:LSTM] %s (score=%.2f)", mlLabel, mlScore),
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
        registry.mu.RLock()
        n := len(registry.patterns)
        registry.mu.RUnlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"status":        "ok",
		"patternCount":  n,
		"uptimeSeconds": int(time.Since(startTime).Seconds()),
		"mlEnabled":     mlClient != nil && mlClient.enabled,
	})
}

func handleMetrics(w http.ResponseWriter, req *http.Request) {
        writeJSON(w, http.StatusOK, map[string]any{
                "totalScans":     totalScans.Load(),
                "totalBlocked":   totalBlocked.Load(),
                "totalFindings":  totalFindings.Load(),
                "uptimeSeconds":  int(time.Since(startTime).Seconds()),
        })
}

func handlePatterns(w http.ResponseWriter, req *http.Request) {
        registry.mu.RLock()
        defer registry.mu.RUnlock()

        cats := map[string]int{}
        for _, p := range registry.patterns {
                cats[p.Category]++
        }
        writeJSON(w, http.StatusOK, map[string]any{
                "total":      len(registry.patterns),
                "categories": cats,
        })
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

        // Register all threat detection patterns
        registerPIIPatterns()
        registerInjectionPatterns()
        registerSafetyPatterns()

	registry.mu.RLock()
	total := len(registry.patterns)
	registry.mu.RUnlock()
	log.Printf("[boot] Loaded %d threat patterns", total)

	initMLClient()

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

        mux := http.NewServeMux()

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

        srv := &http.Server{
                Addr:         fmt.Sprintf(":%s", port),
                Handler:      mux,
                ReadTimeout:  15 * time.Second,
                WriteTimeout: 15 * time.Second,
                IdleTimeout:  60 * time.Second,
        }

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
                log.Fatal(srv.ListenAndServeTLS(tlsCert, tlsKey))
        }

        log.Printf("[boot] Listening on :%s (dev_mode=%s)", port, os.Getenv("SCANNER_DEV_MODE"))
        if err := srv.ListenAndServe(); err != nil {
                log.Fatalf("[fatal] %v", err)
        }
}
