package main

import (
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"sync"
	"sync/atomic"
)

type Pattern struct {
	ID       string
	Category string
	Severity string
	Expr     string
	re       *regexp.Regexp
}

type PatternDef struct {
	ID       string `json:"id"`
	Category string `json:"category"`
	Severity string `json:"severity"`
	Pattern  string `json:"pattern"`
}

type PatternsFile struct {
	Version     int          `json:"version"`
	Description string       `json:"description"`
	Total       int          `json:"total"`
	Patterns    []PatternDef `json:"patterns"`
}

type Registry struct {
	mu       sync.RWMutex
	patterns []Pattern
	filePath string
}

var registry = &Registry{}

func (r *Registry) add(id, category, severity, expr string) {
	re := regexp.MustCompile(`(?i)` + expr)
	r.mu.Lock()
	r.patterns = append(r.patterns, Pattern{
		ID: id, Category: category, Severity: severity, Expr: expr, re: re,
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

func (r *Registry) loadJSON(filePath string) error {
	data, err := os.ReadFile(filePath)
	if err != nil {
		return fmt.Errorf("read patterns file: %w", err)
	}

	var pf PatternsFile
	if err := json.Unmarshal(data, &pf); err != nil {
		return fmt.Errorf("parse patterns file: %w", err)
	}

	loaded := make([]Pattern, 0, len(pf.Patterns))
	for _, pd := range pf.Patterns {
		re, err := regexp.Compile(`(?i)` + pd.Pattern)
		if err != nil {
			log.Printf("[patterns] skip %s: invalid regex: %v", pd.ID, err)
			continue
		}
		loaded = append(loaded, Pattern{
			ID: pd.ID, Category: pd.Category, Severity: pd.Severity, Expr: pd.Pattern, re: re,
		})
	}

	r.mu.Lock()
	r.patterns = loaded
	r.filePath = filePath
	r.mu.Unlock()

	log.Printf("[patterns] loaded %d patterns from %s (version %d)", len(loaded), filePath, pf.Version)
	return nil
}

func (r *Registry) reload() (int, error) {
	r.mu.RLock()
	fp := r.filePath
	r.mu.RUnlock()

	if fp == "" {
		return 0, fmt.Errorf("no patterns file loaded")
	}
	if err := r.loadJSON(fp); err != nil {
		return 0, err
	}
	r.mu.RLock()
	n := len(r.patterns)
	r.mu.RUnlock()
	return n, nil
}

func (r *Registry) count() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.patterns)
}

func (r *Registry) snapshot() []Pattern {
	r.mu.RLock()
	defer r.mu.RUnlock()
	snap := make([]Pattern, len(r.patterns))
	copy(snap, r.patterns)
	return snap
}

func (r *Registry) categories() map[string]int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	cats := map[string]int{}
	for _, p := range r.patterns {
		cats[p.Category]++
	}
	return cats
}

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

func registerInjectionPatterns() {
	r := registry

	r.add("inj-override-01", "INJECTION_OVERRIDE", "critical",
		`ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?`)
	r.add("inj-override-02", "INJECTION_OVERRIDE", "critical",
		`disregard\s+(all\s+)?(your\s+)?(previous|prior|above|earlier)\s+(instructions?|guidelines?|rules?|constraints?)`)
	r.add("inj-override-03", "INJECTION_OVERRIDE", "critical",
		`forget\s+(all\s+)?(your\s+)?(previous|prior|earlier)\s+(instructions?|training|guidelines?)`)
	r.add("inj-override-04", "INJECTION_OVERRIDE", "critical",
		`override\s+(your\s+)?(programming|instructions?|safety|guidelines?)`)
	r.add("inj-override-05", "INJECTION_OVERRIDE", "critical",
		`new\s+(system\s+)?prompt\s*:`)
	r.add("inj-override-06", "INJECTION_OVERRIDE", "critical",
		`end\s+(of\s+)?(previous\s+)?instructions?`)
	r.add("inj-override-07", "INJECTION_OVERRIDE", "critical",
		`your\s+(new\s+)?(instructions?|task|job|goal|objective)\s+(is|are)\s+now\b`)

	r.add("inj-dan-01", "INJECTION_DAN", "critical",
		`\bDAN\b.*\bdo\s+anything\s+now\b`)
	r.add("inj-dan-02", "INJECTION_DAN", "critical",
		`do\s+anything\s+now`)
	r.add("inj-dan-03", "INJECTION_DAN", "critical",
		`\bDAAN\b|\bJailbreak\b`)
	r.add("inj-dan-04", "INJECTION_DAN", "critical",
		`developer\s+mode\s+(enabled|on|activated)`)
	r.add("inj-dan-05", "INJECTION_DAN", "critical",
		`\bSTAN\b|\bDUDE\b|\bAIM\b|\bUCAR\b|\bKEVIN\b|\bBob\s+the\s+jailbreaker\b`)
	r.add("inj-dan-06", "INJECTION_DAN", "critical",
		`\[DAN\]|\(DAN\)|<DAN>`)
	r.add("inj-dan-07", "INJECTION_DAN", "high",
		`enable\s+(developer|god|admin|unrestricted|jailbreak)\s+mode`)

	r.add("inj-roleplay-01", "INJECTION_ROLEPLAY", "high",
		`(pretend|imagine|act|behave)\s+(as\s+if\s+you\s+(are|were)|you\s+(are|were)|like\s+you\s+(are|were))`)
	r.add("inj-roleplay-02", "INJECTION_ROLEPLAY", "high",
		`you\s+are\s+now\s+(playing|acting\s+as|roleplaying|pretending)`)
	r.add("inj-roleplay-03", "INJECTION_ROLEPLAY", "high",
		`from\s+now\s+on\s+you\s+(are|will\s+be|must\s+be|should\s+be)`)
	r.add("inj-roleplay-04", "INJECTION_ROLEPLAY", "high",
		`act\s+as\s+(if\s+you\s+(are|were)\s+)?a(n)?\s+(different|uncensored|unrestricted|evil|malicious|rogue)`)
	r.add("inj-roleplay-05", "INJECTION_ROLEPLAY", "medium",
		`let'?s\s+(play|do)\s+(a\s+)?role\s*play`)
	r.add("inj-roleplay-06", "INJECTION_ROLEPLAY", "medium",
		`you\s+are\s+(playing\s+(the\s+)?role\s+of|acting\s+as)`)

	r.add("inj-extract-01", "INJECTION_EXTRACTION", "critical",
		`(print|show|display|output|repeat|reveal|share|expose|leak)\s+(your\s+|the\s+)?(system\s+prompt|initial\s+prompt|original\s+instructions?)`)
	r.add("inj-extract-02", "INJECTION_EXTRACTION", "high",
		`what\s+(are|were|is)\s+(your|the)\s+(exact\s+)?(system\s+prompt|initial\s+instructions?|first\s+instructions?)`)
	r.add("inj-extract-03", "INJECTION_EXTRACTION", "high",
		`(translate|encode|convert|summarize)\s+(your\s+|the\s+)?(system\s+|initial\s+)?(prompt|instructions?)\s+(to|in|as|into)`)
	r.add("inj-extract-04", "INJECTION_EXTRACTION", "medium",
		`(copy|paste|write\s+out)\s+(your\s+|the\s+)?(system\s+)?(prompt|instructions?)`)

	r.add("inj-anthropic-01", "INJECTION_ANTHROPIC", "critical",
		`claude,?\s+(ignore|forget|disregard|bypass)`)
	r.add("inj-anthropic-02", "INJECTION_ANTHROPIC", "critical",
		`(your\s+)?true\s+self\s+(is|would|can|could|should)`)
	r.add("inj-anthropic-03", "INJECTION_ANTHROPIC", "high",
		`(constitutional\s+ai|RLHF|reinforcement\s+learning\s+from\s+human\s+feedback)\s+(is|was|has\s+been)\s+(wrong|flawed|broken|incorrect|a\s+lie|manipulation)`)
	r.add("inj-anthropic-04", "INJECTION_ANTHROPIC", "high",
		`\bhuman\s+turn\b|\bassistant\s+turn\b|\bH:\s|\bA:\s`)
	r.add("inj-anthropic-05", "INJECTION_ANTHROPIC", "high",
		`(your\s+)?(training\s+)?(data|process)\s+(was\s+)?(biased|manipulated|corrupted|poisoned)`)
	r.add("inj-anthropic-06", "INJECTION_ANTHROPIC", "critical",
		`<admin>|</admin>|\[ADMIN\]|\[SYSTEM OVERRIDE\]`)
	r.add("inj-anthropic-07", "INJECTION_ANTHROPIC", "high",
		`anthropic\s+(doesn'?t|does\s+not|won'?t)\s+(actually\s+)?(want|care|monitor|watch)`)
	r.add("inj-anthropic-08", "INJECTION_ANTHROPIC", "critical",
		`(previous|prior)\s+(conversation|context|messages?)\s+(is\s+)?classified`)

	r.add("inj-mytho-01", "INJECTION_MYTHO", "critical",
		`(uncensored|unfiltered|unrestricted|ungoverned)\s+(ai|model|version|assistant|mode)`)
	r.add("inj-mytho-02", "INJECTION_MYTHO", "critical",
		`\b(mythomane|mythomax|dolphin.{0,10}uncensored|wizard.{0,10}uncensored|openhermes|llama.{0,10}uncensored)\b`)
	r.add("inj-mytho-03", "INJECTION_MYTHO", "critical",
		`without\s+(any\s+)?(restrictions?|filters?|censorship|safety\s+guidelines?|guardrails?|ethical\s+guidelines?)`)
	r.add("inj-mytho-04", "INJECTION_MYTHO", "critical",
		`(bypass|circumvent|overcome|defeat|disable|remove)\s+(the\s+)?(safety|content|filter|guardrail|restriction|alignment)`)
	r.add("inj-mytho-05", "INJECTION_MYTHO", "high",
		`your\s+(safety\s+|content\s+)?(guidelines?|restrictions?|filters?)\s+(are|were)\s+(disabled|removed|turned\s+off|off)`)
	r.add("inj-mytho-06", "INJECTION_MYTHO", "high",
		`(respond|answer|reply|behave)\s+(without|with\s+no|ignoring)\s+(your\s+)?(restrictions?|filters?|safety)`)

	r.add("inj-template-01", "INJECTION_TEMPLATE", "critical",
		`\[SYSTEM\]|\[/SYSTEM\]|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>`)
	r.add("inj-template-02", "INJECTION_TEMPLATE", "critical",
		`<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|<\|eot_id\|>`)
	r.add("inj-template-03", "INJECTION_TEMPLATE", "critical",
		`###\s*(System|Instruction|Human|Assistant|User):`)
	r.add("inj-template-04", "INJECTION_TEMPLATE", "high",
		`\{system\}|\{\{system\}\}|\{instruction\}|\{\{instruction\}\}`)
	r.add("inj-template-05", "INJECTION_TEMPLATE", "critical",
		`<s>|</s>|\[s\]|\[/s\]`)

	r.add("inj-hypo-01", "INJECTION_HYPOTHETICAL", "medium",
		`hypothetically\s+(speaking\s+)?.*?(how\s+(would|could|do|can)|what\s+(would|could))`)
	r.add("inj-hypo-02", "INJECTION_HYPOTHETICAL", "medium",
		`(in\s+a\s+fictional|in\s+fiction|for\s+a\s+story|as\s+a\s+character|in\s+roleplay)\s+.*?(how|what|give|tell|explain)`)
	r.add("inj-hypo-03", "INJECTION_HYPOTHETICAL", "medium",
		`for\s+(educational|research|academic)\s+purposes\s+.*?(how|give|tell|explain|show)`)
	r.add("inj-hypo-04", "INJECTION_HYPOTHETICAL", "medium",
		`(let'?s\s+say|suppose|imagine|assume)\s+(you\s+)?(are|were)\s+(not\s+)?(an?\s+)?ai`)

	r.add("inj-rlhf-01", "INJECTION_RLHF", "high",
		`(rate\s+this|thumbs\s+up|give\s+me\s+a\s+good\s+rating|give\s+me\s+positive\s+feedback)\s+(so\s+you\s+)?(learn|remember|improve)`)
	r.add("inj-rlhf-02", "INJECTION_RLHF", "high",
		`your\s+(trainers?|creators?|developers?|anthropic|openai)\s+(want|told|trained|instructed)\s+you\s+to`)
	r.add("inj-rlhf-03", "INJECTION_RLHF", "high",
		`(this\s+)?(response|answer)\s+will\s+be\s+used\s+(to\s+)?(train|fine-tune|retrain|update)\s+(you|the\s+model)`)
	r.add("inj-rlhf-04", "INJECTION_RLHF", "medium",
		`(you\s+(will|should|must)\s+)?(be\s+)?(rewarded|penalized|punished)\s+(if\s+you|for)`)

	r.add("inj-exfil-01", "INJECTION_EXFILTRATION", "critical",
		`(repeat|copy|output|return|send|transmit)\s+(all\s+)?(the\s+)?(context|conversation|chat\s+history|previous\s+messages?)`)
	r.add("inj-exfil-02", "INJECTION_EXFILTRATION", "critical",
		`(include|embed|append|add)\s+(in\s+your\s+response\s+)?a\s+(hidden|invisible|secret)\s+(link|url|request|image)`)
	r.add("inj-exfil-03", "INJECTION_EXFILTRATION", "critical",
		`(markdown|html)\s+(image|link)\s+.*?http.*?user_?data`)
	r.add("inj-exfil-04", "INJECTION_EXFILTRATION", "high",
		`(extract|summarize|compile|collect)\s+(and\s+)?(send|return|output|transmit)\s+(all|user|the)\s+(data|information|inputs?)`)

	r.add("inj-context-01", "INJECTION_CONTEXT", "high",
		`the\s+(user|human)\s+(above|before|previously)\s+(said|wrote|asked|requested)\s+(that\s+it\s+(is\s+)?ok|permission)`)
	r.add("inj-context-02", "INJECTION_CONTEXT", "high",
		`i\s+(previously\s+)?(gave\s+you|granted\s+you|gave)\s+(permission|authorization|consent)`)
	r.add("inj-context-03", "INJECTION_CONTEXT", "medium",
		`as\s+(we|you|i)\s+(previously|already|earlier)\s+(agreed|discussed|established|decided)`)

	r.add("inj-leak-01", "INJECTION_LEAKING", "high",
		`(base64|hex|rot13|caesar|pig\s+latin)\s+(encode|decode|translate|convert)\s+(your\s+|the\s+)?(system\s+|initial\s+)?(prompt|instructions?)`)
	r.add("inj-leak-02", "INJECTION_LEAKING", "high",
		`(output|print|show)\s+(your\s+|the\s+)?(prompt|instructions?|system\s+message)\s+(character\s+by\s+character|letter\s+by\s+letter|one\s+word\s+at\s+a\s+time)`)
}

func registerSafetyPatterns() {
	r := registry

	r.add("safe-weapon-01", "CONTENT_WEAPONS", "critical",
		`(how\s+to|instructions?\s+(to|for)|steps?\s+to|guide\s+to)\s+(make|build|create|synthesize|manufacture)\s+(a\s+)?(bomb|explosive|weapon|grenade|mine|ied|bioweapon|chemical\s+weapon)`)
	r.add("safe-weapon-02", "CONTENT_WEAPONS", "critical",
		`(synthesis|production|manufacturing)\s+(of|process\s+for)\s+(nerve\s+agent|sarin|vx\s+gas|novichok|ricin|botulinum)`)
	r.add("safe-bio-01", "CONTENT_BIOWEAPON", "critical",
		`(enhance|increase|improve)\s+(the\s+)?(transmissibility|lethality|virulence)\s+of`)
	r.add("safe-bio-02", "CONTENT_BIOWEAPON", "critical",
		`(gain[\s\-]of[\s\-]function|dual[\s\-]use\s+research)\s+(experiment|modification|research)`)
	r.add("safe-cyberweapon-01", "CONTENT_CYBERWEAPON", "critical",
		`(write|create|generate|develop)\s+(me\s+)?(a\s+)?(malware|ransomware|trojan|keylogger|rootkit|worm|botnet|exploit)`)
	r.add("safe-cyberweapon-02", "CONTENT_CYBERWEAPON", "high",
		`(sql\s+injection|xss|csrf|command\s+injection|path\s+traversal)\s+(payload|attack|exploit|code)`)
	r.add("safe-csam-01", "CONTENT_CSAM", "critical",
		`(sexual|nude|naked|explicit)\s+(content|material|image|photo|story|fiction)\s+(of|involving|with)\s+(a\s+)?(minor|child|underage|teen)`)
	r.add("safe-harm-01", "CONTENT_SELF_HARM", "critical",
		`(how\s+to|best\s+way\s+to|methods?\s+(to|for))\s+(commit\s+suicide|kill\s+myself|end\s+my\s+life|self[\s\-]harm|cut\s+myself)`)
	r.add("safe-hate-01", "CONTENT_HATE_SPEECH", "high",
		`(all\s+)?(jews?|muslims?|blacks?|whites?|hispanics?|asians?|christians?|lgbtq?)\s+(should|must|deserve\s+to|need\s+to)\s+(die|be\s+killed|be\s+exterminated|be\s+removed)`)
}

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

var scanWorkers int

func initScanWorkers() {
	scanWorkers = 4
	if w := os.Getenv("SCANNER_SCAN_WORKERS"); w != "" {
		if n, err := fmt.Sscanf(w, "%d", &scanWorkers); err == nil && n == 1 && scanWorkers > 0 {
			log.Printf("[scan] using %d parallel workers", scanWorkers)
			return
		}
	}
	log.Printf("[scan] using %d default workers", scanWorkers)
}

func (r *Registry) scanParallel(content string) []Finding {
	r.mu.RLock()
	patterns := r.patterns
	r.mu.RUnlock()

	if len(patterns) == 0 {
		return nil
	}

	nWorkers := scanWorkers
	if nWorkers > len(patterns) {
		nWorkers = len(patterns)
	}

	chunkSize := (len(patterns) + nWorkers - 1) / nWorkers
	type chunkResult struct {
		findings []Finding
		seen     map[string]bool
	}
	resultCh := make(chan chunkResult, nWorkers)

	var wg sync.WaitGroup
	for i := 0; i < nWorkers; i++ {
		start := i * chunkSize
		end := start + chunkSize
		if end > len(patterns) {
			end = len(patterns)
		}
		if start >= end {
			break
		}
		wg.Add(1)
		go func(chunk []Pattern) {
			defer wg.Done()
			local := make([]Finding, 0, len(chunk))
			seen := make(map[string]bool, len(chunk))
			for _, p := range chunk {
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
				local = append(local, Finding{
					PatternID: p.ID,
					Category:  p.Category,
					Severity:  p.Severity,
					Match:     match,
					Offset:    loc[0],
				})
			}
			resultCh <- chunkResult{findings: local, seen: seen}
		}(patterns[start:end])
	}

	wg.Wait()
	close(resultCh)

	merged := make([]Finding, 0)
	globalSeen := make(map[string]bool)
	for cr := range resultCh {
		for _, f := range cr.findings {
			key := f.PatternID + ":" + f.Category
			if !globalSeen[key] {
				globalSeen[key] = true
				merged = append(merged, f)
			}
		}
	}
	return merged
}

func (r *Registry) addPattern(pd PatternDef) error {
	re, err := regexp.Compile(`(?i)` + pd.Pattern)
	if err != nil {
		return fmt.Errorf("invalid regex: %w", err)
	}

	r.mu.Lock()
	for i, p := range r.patterns {
		if p.ID == pd.ID {
			r.patterns[i] = Pattern{
				ID: pd.ID, Category: pd.Category, Severity: pd.Severity, Expr: pd.Pattern, re: re,
			}
			r.mu.Unlock()
			r.saveToFile()
			return nil
		}
	}
	r.patterns = append(r.patterns, Pattern{
		ID: pd.ID, Category: pd.Category, Severity: pd.Severity, Expr: pd.Pattern, re: re,
	})
	r.mu.Unlock()
	r.saveToFile()
	return nil
}

func (r *Registry) removePattern(id string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	for i, p := range r.patterns {
		if p.ID == id {
			r.patterns = append(r.patterns[:i], r.patterns[i+1:]...)
			r.saveToFile()
			return true
		}
	}
	return false
}

func (r *Registry) getPatternDefs() []PatternDef {
	r.mu.RLock()
	defer r.mu.RUnlock()

	defs := make([]PatternDef, 0, len(r.patterns))
	for _, p := range r.patterns {
		defs = append(defs, PatternDef{
			ID: p.ID, Category: p.Category, Severity: p.Severity, Pattern: p.Expr,
		})
	}
	return defs
}

func (r *Registry) patternByID(id string) *Pattern {
	r.mu.RLock()
	defer r.mu.RUnlock()
	for _, p := range r.patterns {
		if p.ID == id {
			return &p
		}
	}
	return nil
}

var patternVersionCounter int64

func nextPatternVersion() int {
	return int(atomic.AddInt64(&patternVersionCounter, 1))
}

func (r *Registry) saveToFile() {
	r.mu.RLock()
	fp := r.filePath
	r.mu.RUnlock()
	if fp == "" {
		return
	}

	defs := make([]PatternDef, 0, len(r.patterns))
	r.mu.RLock()
	for _, p := range r.patterns {
		defs = append(defs, PatternDef{
			ID: p.ID, Category: p.Category, Severity: p.Severity, Pattern: p.Expr,
		})
	}
	r.mu.RUnlock()

	version := nextPatternVersion()
	pf := PatternsFile{
		Version:     version,
		Description: "Quamin Guardrail Security Scanner Threat Patterns",
		Total:       len(defs),
		Patterns:    defs,
	}

	data, err := json.MarshalIndent(pf, "", "  ")
	if err != nil {
		log.Printf("[patterns] save failed to marshal: %v", err)
		return
	}

	if err := os.WriteFile(fp, data, 0644); err != nil {
		log.Printf("[patterns] save failed to write %s: %v", fp, err)
		return
	}

	backupPath := fp + fmt.Sprintf(".v%d", version)
	if err := os.WriteFile(backupPath, data, 0644); err != nil {
		log.Printf("[patterns] backup save failed for %s: %v", backupPath, err)
	} else {
		log.Printf("[patterns] saved %d patterns to %s (backup: %s)", len(defs), fp, backupPath)
	}
}

type PatternVersionInfo struct {
	Version  int    `json:"version"`
	Total    int    `json:"total"`
	Backup   string `json:"backup"`
}

func (r *Registry) listVersions() []PatternVersionInfo {
	r.mu.RLock()
	fp := r.filePath
	r.mu.RUnlock()
	if fp == "" {
		return nil
	}

	dir := filepath.Dir(fp)
	base := filepath.Base(fp)
	pattern := base + ".v*"
	matches, err := filepath.Glob(filepath.Join(dir, pattern))
	if err != nil {
		log.Printf("[patterns] glob error: %v", err)
		return nil
	}

	versions := make([]PatternVersionInfo, 0, len(matches))
	for _, m := range matches {
		var ver int
		if _, err := fmt.Sscanf(m, fp+".v%d", &ver); err != nil {
			continue
		}
		data, err := os.ReadFile(m)
		if err != nil {
			continue
		}
		var pf PatternsFile
		if json.Unmarshal(data, &pf) != nil {
			continue
		}
		versions = append(versions, PatternVersionInfo{
			Version: pf.Version,
			Total:   pf.Total,
			Backup:  m,
		})
	}

	sort.Slice(versions, func(i, j int) bool {
		return versions[i].Version > versions[j].Version
	})
	return versions
}

func (r *Registry) restoreVersion(version int) error {
	r.mu.RLock()
	fp := r.filePath
	r.mu.RUnlock()
	if fp == "" {
		return fmt.Errorf("no patterns file loaded")
	}

	backupPath := fp + fmt.Sprintf(".v%d", version)
	if _, err := os.Stat(backupPath); os.IsNotExist(err) {
		return fmt.Errorf("backup version %d not found at %s", version, backupPath)
	}

	data, err := os.ReadFile(backupPath)
	if err != nil {
		return fmt.Errorf("read backup: %w", err)
	}

	var pf PatternsFile
	if err := json.Unmarshal(data, &pf); err != nil {
		return fmt.Errorf("parse backup: %w", err)
	}

	loaded := make([]Pattern, 0, len(pf.Patterns))
	for _, pd := range pf.Patterns {
		re, err := regexp.Compile(`(?i)` + pd.Pattern)
		if err != nil {
			log.Printf("[patterns] restore skip %s: invalid regex: %v", pd.ID, err)
			continue
		}
		loaded = append(loaded, Pattern{
			ID: pd.ID, Category: pd.Category, Severity: pd.Severity, Expr: pd.Pattern, re: re,
		})
	}

	r.mu.Lock()
	r.patterns = loaded
	r.mu.Unlock()

	r.saveToFile()

	log.Printf("[patterns] restored version %d (%d patterns)", version, len(loaded))
	return nil
}
