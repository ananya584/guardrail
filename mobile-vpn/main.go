// Quamin Guardrail — Mobile VPN Service
// WireGuard peer management, transparent HTTP proxy for AI traffic interception,
// SNI-based HTTPS AI domain detection, and integration with Guardrail's Security Scanner.
//
// Manages mobile device enrollment via WireGuard, intercepts AI API calls from
// VPN-routed traffic, scans content against 92 threat patterns, and logs
// per-device AI activity to the Guardrail API.
//
// Architecture:
//   Mobile Device ──WireGuard──> GCP VM (wg0) ──> HTTP Proxy (port 3009)
//                                                   │
//                                                   ├──> Guardrail API (port 3000)
//                                                   │      └── telemetry_events
//                                                   └──> Security Scanner (port 8080)
//                                                          └── 92 threat patterns
//
// REST API (port 3008):
//   GET    /health                    — health check
//   POST   /devices                   — enroll device, returns WireGuard config
//   GET    /devices                   — list enrolled devices
//   GET    /devices/:pubkey           — get device detail
//   DELETE /devices/:pubkey           — revoke device
//   POST   /devices/:pubkey/block     — block device
//   POST   /devices/:pubkey/unblock   — unblock device
//   GET    /activity?device=pubkey    — per-device AI activity
//   GET    /stats                     — aggregate stats

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
)

// ─────────────────────────────────────────────
// Configuration
// ─────────────────────────────────────────────

var (
	mgmtPort        = "3008"
	proxyPort       = "3009"
	guardrailAPI    = "http://127.0.0.1:3000"
	scannerURL      = "http://127.0.0.1:8080"
	sessionMLURL    = ""
	wgInterface     = "wg0"
	vpnSubnet       = "10.254.0.0/24"
	vpnServerIP     = "10.254.0.1"
	stateFile       = "data/mobile-vpn-state.json"
	configFile      = "data/wg0.conf"
	cleanupInterval = 1 * time.Hour
)

var (
	serverPublicIP string
	aiDomains      = loadAIDomains()
	serviceAPIKey  string
)

func init() {
	if ip := os.Getenv("SERVER_PUBLIC_IP"); ip != "" {
		serverPublicIP = ip
	} else {
		serverPublicIP = "34.63.229.192"
	}
	if port := os.Getenv("MGMT_PORT"); port != "" {
		mgmtPort = port
	}
	if port := os.Getenv("PROXY_PORT"); port != "" {
		proxyPort = port
	}
	if u := os.Getenv("GUARDRAIL_API"); u != "" {
		guardrailAPI = u
	}
	if u := os.Getenv("SCANNER_URL"); u != "" {
		scannerURL = u
	}
	if u := strings.TrimRight(strings.TrimSpace(os.Getenv("SESSION_ML_URL")), "/"); u != "" {
		sessionMLURL = u
	}
	serviceAPIKey = strings.TrimSpace(os.Getenv("SERVICE_API_KEY"))
}

// ─────────────────────────────────────────────
// Data types
// ─────────────────────────────────────────────

type Device struct {
	PublicKey     string        `json:"publicKey"`
	PrivateKey    string        `json:"-"` // never serialized
	PresharedKey  string        `json:"-"`
	VPNIP         string        `json:"vpnIP"`
	Name          string        `json:"name"`
	Owner         string        `json:"owner"`
	Platform      string        `json:"platform"` // ios, android
	RoutingPolicy RoutingPolicy `json:"routingPolicy"`
	EnrolledAt    time.Time     `json:"enrolledAt"`
	LastSeenAt    time.Time     `json:"lastSeenAt"`
	Blocked       bool          `json:"blocked"`
	ActivityCount int           `json:"activityCount"`
}

type RoutingPolicy struct {
	Mode                  string   `json:"mode"`
	AllowedCIDRs          []string `json:"allowedCidrs,omitempty"`
	ExcludedCIDRs         []string `json:"excludedCidrs,omitempty"`
	AssociatedDomains     []string `json:"associatedDomains,omitempty"`
	IncludedApplications  []string `json:"includedApplications,omitempty"`
	ExcludedApplications  []string `json:"excludedApplications,omitempty"`
	RequiresPlatformScope bool     `json:"requiresPlatformScope"`
	Notes                 []string `json:"notes,omitempty"`
}

type EnrollmentRequest struct {
	Name          string         `json:"name"`
	Owner         string         `json:"owner"`
	Platform      string         `json:"platform"`
	RoutingPolicy *RoutingPolicy `json:"routingPolicy,omitempty"`
}

type RoutingPolicyUpdateRequest struct {
	RoutingPolicy *RoutingPolicy `json:"routingPolicy"`
}

type PlatformGuidance struct {
	Platform              string   `json:"platform"`
	RoutingMode           string   `json:"routingMode"`
	CanUseWireGuardConfig bool     `json:"canUseWireGuardConfig"`
	RequiresMDMOrNE       bool     `json:"requiresMdmOrNetworkExtension"`
	SupportsPerAppVPN     bool     `json:"supportsPerAppVpn"`
	RecommendedDeployment string   `json:"recommendedDeployment"`
	RecommendedAppScope   string   `json:"recommendedAppScope"`
	AllowedCIDRs          []string `json:"allowedCidrs,omitempty"`
	AssociatedDomains     []string `json:"associatedDomains,omitempty"`
	IncludedApplications  []string `json:"includedApplications,omitempty"`
	ExcludedApplications  []string `json:"excludedApplications,omitempty"`
	OperatorSteps         []string `json:"operatorSteps"`
	Warnings              []string `json:"warnings,omitempty"`
}

type AIActivity struct {
	DevicePubKey string    `json:"devicePubKey"`
	DeviceName   string    `json:"deviceName"`
	DeviceIP     string    `json:"deviceIP"`
	ActivityID   string    `json:"activityId"`
	Domain       string    `json:"domain"`
	Path         string    `json:"path"`
	AIService    string    `json:"aiService"`
	Method       string    `json:"method"`
	DetectedAt   time.Time `json:"detectedAt"`
	ContentLen   int       `json:"contentLen"`
	Threats      []Threat  `json:"threats,omitempty"`
	MLScore      float64   `json:"mlScore,omitempty"`
	MLRisk       string    `json:"mlRisk,omitempty"`
	MLReasons    []string  `json:"mlReasons,omitempty"`
}

type Threat struct {
	PatternID string `json:"patternId"`
	Category  string `json:"category"`
	Severity  string `json:"severity"`
	Match     string `json:"match"`
}

type AIDomainEntry struct {
	Domain  string   `json:"domain"`
	Service string   `json:"service"`
	Paths   []string `json:"paths,omitempty"`
}

type ScannerRequest struct {
	Content  string            `json:"content"`
	Context  string            `json:"context,omitempty"`
	Metadata map[string]string `json:"metadata,omitempty"`
}

type ScannerResponse struct {
	Findings   []Threat `json:"findings"`
	Action     string   `json:"action"`
	Severity   string   `json:"severity"`
	Score      float64  `json:"score"`
	MLScore    float64  `json:"mlScore"`
	DurationMs int      `json:"durationMs"`
}

type GuardrailEventPayload struct {
	UserEmail  string `json:"userEmail"`
	ClientName string `json:"clientName"`
	Prompt     string `json:"prompt,omitempty"`
	Response   string `json:"response,omitempty"`
	Model      string `json:"model,omitempty"`
	Status     string `json:"status"`
	Source     string `json:"source"`
}

type SessionMLAnalyzeRequest struct {
	SessionID        string                   `json:"session_id"`
	UserID           string                   `json:"user_id,omitempty"`
	IP               string                   `json:"ip,omitempty"`
	UserAgent        string                   `json:"user_agent,omitempty"`
	RequestCount     int                      `json:"request_count"`
	DurationMin      float64                  `json:"duration_min"`
	CurrentRiskScore float64                  `json:"current_risk_score"`
	PagesVisited     []string                 `json:"pages_visited"`
	RecentActions    []map[string]interface{} `json:"recent_actions,omitempty"`
	ActionCount      int                      `json:"action_count,omitempty"`
	IsVPN            bool                     `json:"is_vpn,omitempty"`
	MFAVerified      bool                     `json:"mfa_verified,omitempty"`
	ConcurrentSess   int                      `json:"concurrent_sessions,omitempty"`
}

type SessionMLAnalyzeResponse struct {
	Score   float64  `json:"score"`
	Reasons []string `json:"reasons"`
	Model   string   `json:"model"`
}

// ─────────────────────────────────────────────
// State management
// ─────────────────────────────────────────────

type State struct {
	mu       sync.RWMutex
	Devices  map[string]*Device      `json:"devices"`
	Activity map[string][]AIActivity `json:"activity"` // pubkey -> activities
	Stats    map[string]int          `json:"stats"`    // service -> count
}

var state = &State{
	Devices:  make(map[string]*Device),
	Activity: make(map[string][]AIActivity),
	Stats:    make(map[string]int),
}

func saveState() {
	state.mu.RLock()
	defer state.mu.RUnlock()
	if err := os.MkdirAll(filepath.Dir(stateFile), 0755); err != nil {
		log.Printf("ERROR mkdir state: %v", err)
		return
	}
	b, _ := json.MarshalIndent(state, "", "  ")
	if err := os.WriteFile(stateFile, b, 0644); err != nil {
		log.Printf("ERROR save state: %v", err)
	}
}

func loadState() {
	b, err := os.ReadFile(stateFile)
	if err != nil {
		if !os.IsNotExist(err) {
			log.Printf("WARN load state: %v", err)
		}
		return
	}
	state.mu.Lock()
	defer state.mu.Unlock()
	if err := json.Unmarshal(b, state); err != nil {
		log.Printf("WARN unmarshal state: %v", err)
	}
	// Ensure maps are initialized
	if state.Devices == nil {
		state.Devices = make(map[string]*Device)
	}
	if state.Activity == nil {
		state.Activity = make(map[string][]AIActivity)
	}
	if state.Stats == nil {
		state.Stats = make(map[string]int)
	}
	for _, device := range state.Devices {
		device.Platform = strings.ToLower(strings.TrimSpace(device.Platform))
		device.RoutingPolicy = normalizeRoutingPolicy(device.Platform, &device.RoutingPolicy)
	}
}

// ─────────────────────────────────────────────
// WireGuard management
// ─────────────────────────────────────────────

func generateKey() (priv, pub string, err error) {
	cmd := exec.Command("wg", "genkey")
	out, err := cmd.Output()
	if err != nil {
		return "", "", fmt.Errorf("wg genkey: %w", err)
	}
	priv = strings.TrimSpace(string(out))
	cmd = exec.Command("wg", "pubkey")
	cmd.Stdin = strings.NewReader(priv)
	out, err = cmd.Output()
	if err != nil {
		return "", "", fmt.Errorf("wg pubkey: %w", err)
	}
	pub = strings.TrimSpace(string(out))
	return priv, pub, nil
}

func generatePresharedKey() (string, error) {
	cmd := exec.Command("wg", "genpsk")
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("wg genpsk: %w", err)
	}
	return strings.TrimSpace(string(out)), nil
}

func addPeer(pubKey, presharedKey, vpnIP string) error {
	cmd := exec.Command("wg", "set", wgInterface,
		"peer", pubKey,
		"preshared-key", presharedKey,
		"allowed-ips", vpnIP+"/32",
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("wg set peer: %s: %w", string(out), err)
	}
	return nil
}

func removePeer(pubKey string) error {
	cmd := exec.Command("wg", "set", wgInterface, "peer", pubKey, "remove")
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("wg remove peer: %s: %w", string(out), err)
	}
	return nil
}

func getServerPubKey() (string, error) {
	cmd := exec.Command("wg", "show", wgInterface, "public-key")
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("wg show pubkey: %w", err)
	}
	return strings.TrimSpace(string(out)), nil
}

func reloadWGConfig() error {
	cmd := exec.Command("wg", "addconf", wgInterface, configFile)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("wg addconf: %s: %w", string(out), err)
	}
	return nil
}

func wgQuickUp() error {
	cmd := exec.Command("wg-quick", "up", wgInterface)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("wg-quick up: %s: %w", string(out), err)
	}
	return nil
}

func wgQuickDown() error {
	cmd := exec.Command("wg-quick", "down", wgInterface)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("wg-quick down: %s: %w", string(out), err)
	}
	return nil
}

func genVPNIP(idx int) string {
	// 10.254.0.x, starting at .2
	return fmt.Sprintf("10.254.0.%d", idx+2)
}

func nextVPNIP() string {
	state.mu.RLock()
	defer state.mu.RUnlock()
	used := make(map[string]bool)
	for _, d := range state.Devices {
		used[d.VPNIP] = true
	}
	for i := 2; i < 255; i++ {
		ip := fmt.Sprintf("10.254.0.%d", i)
		if !used[ip] {
			return ip
		}
	}
	return ""
}

// ─────────────────────────────────────────────
// WireGuard config generation
// ─────────────────────────────────────────────

type WireGuardConfig struct {
	Interface struct {
		PrivateKey string `json:"privateKey"`
		Address    string `json:"address"`
		DNS        string `json:"dns"`
	} `json:"interface"`
	Peer struct {
		PublicKey    string `json:"publicKey"`
		PresharedKey string `json:"presharedKey"`
		Endpoint     string `json:"endpoint"`
		AllowedIPs   string `json:"allowedIPs"`
	} `json:"peer"`
}

func generateConfig(privKey, pubKey, psk, vpnIP string, policy RoutingPolicy) WireGuardConfig {
	var cfg WireGuardConfig
	cfg.Interface.PrivateKey = privKey
	cfg.Interface.Address = vpnIP + "/32"
	cfg.Interface.DNS = vpnIP // use VPN gateway as DNS
	cfg.Peer.PublicKey = pubKey
	cfg.Peer.PresharedKey = psk
	cfg.Peer.Endpoint = serverPublicIP + ":51820"
	cfg.Peer.AllowedIPs = strings.Join(policy.AllowedCIDRs, ", ")
	return cfg
}

func defaultRoutingPolicy(platform string) RoutingPolicy {
	notes := []string{
		"Default policy is split-tunnel to avoid breaking consumer/mobile apps.",
		"To inspect public AI traffic, route managed apps or explicit destination CIDRs through the tunnel.",
	}

	policy := RoutingPolicy{
		Mode:         "split_cidr",
		AllowedCIDRs: []string{"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"},
		Notes:        notes,
	}

	switch platform {
	case "android":
		policy.RequiresPlatformScope = true
		policy.Notes = append(policy.Notes,
			"Android supports per-app VPN allow/disallow lists outside raw WireGuard config.",
		)
	case "ios":
		policy.RequiresPlatformScope = true
		policy.Notes = append(policy.Notes,
			"iOS app scoping requires MDM/Network Extension per-app VPN or destination-based routing.",
		)
	}

	return policy
}

func isSupportedRoutingMode(mode string) bool {
	switch mode {
	case "full_tunnel", "split_cidr", "managed_apps", "ai_only":
		return true
	default:
		return false
	}
}

func validateRoutingPolicy(platform string, requested *RoutingPolicy) (RoutingPolicy, error) {
	if requested == nil {
		return defaultRoutingPolicy(platform), nil
	}

	mode := strings.ToLower(strings.TrimSpace(requested.Mode))
	if mode == "" {
		mode = defaultRoutingPolicy(platform).Mode
	}
	if !isSupportedRoutingMode(mode) {
		return RoutingPolicy{}, fmt.Errorf("unsupported routing mode %q", requested.Mode)
	}

	includedApps := sanitizeStringList(requested.IncludedApplications)
	excludedApps := sanitizeStringList(requested.ExcludedApplications)
	if len(includedApps) > 0 && len(excludedApps) > 0 {
		return RoutingPolicy{}, fmt.Errorf("includedApplications and excludedApplications cannot both be set")
	}

	associatedDomains := sanitizeStringList(requested.AssociatedDomains)
	allowedCIDRs := sanitizeCIDRList(requested.AllowedCIDRs)
	if len(requested.AllowedCIDRs) > 0 && len(allowedCIDRs) == 0 && mode != "full_tunnel" {
		return RoutingPolicy{}, fmt.Errorf("allowedCidrs must contain at least one valid CIDR")
	}

	switch mode {
	case "managed_apps":
		if len(includedApps) == 0 && len(excludedApps) == 0 {
			return RoutingPolicy{}, fmt.Errorf("managed_apps requires includedApplications or excludedApplications")
		}
	case "ai_only":
		if len(includedApps) == 0 && len(excludedApps) == 0 && len(associatedDomains) == 0 && len(allowedCIDRs) == 0 {
			return RoutingPolicy{}, fmt.Errorf("ai_only requires associatedDomains, application scope, or allowedCidrs")
		}
	case "split_cidr":
		if len(requested.AllowedCIDRs) > 0 && len(allowedCIDRs) == 0 {
			return RoutingPolicy{}, fmt.Errorf("split_cidr requires valid allowedCidrs")
		}
	}

	return normalizeRoutingPolicy(platform, requested), nil
}

func normalizeRoutingPolicy(platform string, requested *RoutingPolicy) RoutingPolicy {
	normalized := defaultRoutingPolicy(platform)
	if requested == nil {
		return normalized
	}

	if mode := strings.ToLower(strings.TrimSpace(requested.Mode)); mode != "" {
		normalized.Mode = mode
	}

	normalized.AssociatedDomains = sanitizeStringList(requested.AssociatedDomains)
	normalized.IncludedApplications = sanitizeStringList(requested.IncludedApplications)
	normalized.ExcludedApplications = sanitizeStringList(requested.ExcludedApplications)
	normalized.ExcludedCIDRs = sanitizeCIDRList(requested.ExcludedCIDRs)
	normalized.Notes = append(normalized.Notes, sanitizeStringList(requested.Notes)...)

	switch normalized.Mode {
	case "full_tunnel":
		normalized.AllowedCIDRs = []string{"0.0.0.0/0", "::/0"}
	case "managed_apps":
		normalized.RequiresPlatformScope = true
		normalized.AllowedCIDRs = normalizeAllowedCIDRs(requested.AllowedCIDRs)
		if len(normalized.AllowedCIDRs) == 0 {
			normalized.AllowedCIDRs = []string{"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"}
		}
		normalized.Notes = append(normalized.Notes,
			"Managed-app mode requires platform enforcement outside the WireGuard config itself.",
		)
	case "ai_only":
		normalized.RequiresPlatformScope = true
		normalized.AllowedCIDRs = normalizeAllowedCIDRs(requested.AllowedCIDRs)
		if len(normalized.AllowedCIDRs) == 0 {
			normalized.AllowedCIDRs = []string{"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"}
		}
		normalized.Notes = append(normalized.Notes,
			"AI-only mode requires app-level VPN scoping or resolved provider destination ranges.",
		)
	case "split_cidr":
		normalized.AllowedCIDRs = normalizeAllowedCIDRs(requested.AllowedCIDRs)
		if len(normalized.AllowedCIDRs) == 0 {
			normalized.AllowedCIDRs = defaultRoutingPolicy(platform).AllowedCIDRs
		}
	default:
		normalized.Mode = "split_cidr"
		normalized.AllowedCIDRs = defaultRoutingPolicy(platform).AllowedCIDRs
		normalized.Notes = append(normalized.Notes,
			fmt.Sprintf("Unknown routing mode requested; falling back to %s.", normalized.Mode),
		)
	}

	if len(normalized.IncludedApplications) > 0 || len(normalized.ExcludedApplications) > 0 || len(normalized.AssociatedDomains) > 0 {
		normalized.RequiresPlatformScope = true
	}

	return normalized
}

func normalizeAllowedCIDRs(cidrs []string) []string {
	clean := sanitizeCIDRList(cidrs)
	if len(clean) == 0 {
		return nil
	}
	return clean
}

func sanitizeCIDRList(values []string) []string {
	seen := make(map[string]struct{}, len(values))
	clean := make([]string, 0, len(values))
	for _, value := range values {
		value = strings.TrimSpace(value)
		if value == "" {
			continue
		}
		if _, _, err := net.ParseCIDR(value); err != nil {
			continue
		}
		if _, ok := seen[value]; ok {
			continue
		}
		seen[value] = struct{}{}
		clean = append(clean, value)
	}
	return clean
}

func sanitizeStringList(values []string) []string {
	seen := make(map[string]struct{}, len(values))
	clean := make([]string, 0, len(values))
	for _, value := range values {
		value = strings.TrimSpace(value)
		if value == "" {
			continue
		}
		if _, ok := seen[value]; ok {
			continue
		}
		seen[value] = struct{}{}
		clean = append(clean, value)
	}
	return clean
}

func shortKey(key string) string {
	if len(key) <= 16 {
		return key
	}
	return key[:16]
}

func buildPlatformGuidance(platform string, policy RoutingPolicy) PlatformGuidance {
	normalizedPlatform := strings.ToLower(strings.TrimSpace(platform))
	guidance := PlatformGuidance{
		Platform:              normalizedPlatform,
		RoutingMode:           policy.Mode,
		CanUseWireGuardConfig: true,
		AllowedCIDRs:          append([]string(nil), policy.AllowedCIDRs...),
		AssociatedDomains:     append([]string(nil), policy.AssociatedDomains...),
		IncludedApplications:  append([]string(nil), policy.IncludedApplications...),
		ExcludedApplications:  append([]string(nil), policy.ExcludedApplications...),
	}

	switch normalizedPlatform {
	case "android":
		guidance.SupportsPerAppVPN = true
		guidance.RecommendedDeployment = "Managed Android device with per-app VPN allow/disallow lists."
		guidance.RecommendedAppScope = "Route only managed AI or enterprise apps through the VPN."
		guidance.OperatorSteps = []string{
			"Import the WireGuard profile for network transport.",
			"Apply Android VPN app allow/disallow lists through the VPN client or MDM.",
			"Keep consumer and banking apps outside the VPN unless there is an explicit business requirement.",
		}
		if policy.RequiresPlatformScope {
			guidance.Warnings = append(guidance.Warnings,
				"Raw WireGuard config cannot enforce Android app scoping by itself; use client or MDM policy.",
			)
		}
	case "ios":
		guidance.SupportsPerAppVPN = true
		guidance.RequiresMDMOrNE = policy.RequiresPlatformScope
		guidance.RecommendedDeployment = "Supervised iOS device with MDM-managed per-app VPN or Network Extension routing."
		guidance.RecommendedAppScope = "Use destination-based routing unless the customer has managed per-app VPN capability."
		guidance.OperatorSteps = []string{
			"Use the WireGuard profile only for transport or destination-based split tunnel.",
			"Use MDM and Network Extension per-app VPN for app-scoped enforcement.",
			"Prefer managed enterprise deployment for AI-only routing on iOS.",
		}
		if policy.RequiresPlatformScope {
			guidance.CanUseWireGuardConfig = false
			guidance.Warnings = append(guidance.Warnings,
				"WireGuard profile alone is not sufficient for iOS app-scoped routing.",
			)
		}
	default:
		guidance.RecommendedDeployment = "Use destination-based split tunnel unless platform-specific app scoping is available."
		guidance.RecommendedAppScope = "Avoid full-tunnel unless required by customer policy."
		guidance.OperatorSteps = []string{
			"Import the WireGuard profile for split-tunnel transport.",
			"Apply platform-specific app scoping outside the raw WireGuard config when available.",
		}
		if policy.RequiresPlatformScope {
			guidance.Warnings = append(guidance.Warnings,
				"App-scoped routing requires platform capabilities outside the base WireGuard profile.",
			)
		}
	}

	switch policy.Mode {
	case "full_tunnel":
		guidance.Warnings = append(guidance.Warnings,
			"Full tunnel can break latency-sensitive or geo-sensitive consumer apps.",
		)
	case "managed_apps":
		guidance.RequiresMDMOrNE = true
		guidance.CanUseWireGuardConfig = normalizedPlatform != "ios"
		guidance.Warnings = append(guidance.Warnings,
			"Managed-app routing must be enforced by the mobile platform or MDM policy.",
		)
	case "ai_only":
		guidance.RequiresMDMOrNE = true
		guidance.Warnings = append(guidance.Warnings,
			"AI-only mode requires app-level scoping or maintained provider destination ranges.",
		)
	}

	return guidance
}

func configForMobileApp(cfg WireGuardConfig) string {
	var b strings.Builder
	b.WriteString("[Interface]\n")
	b.WriteString(fmt.Sprintf("PrivateKey = %s\n", cfg.Interface.PrivateKey))
	b.WriteString(fmt.Sprintf("Address = %s\n", cfg.Interface.Address))
	b.WriteString(fmt.Sprintf("DNS = %s\n", cfg.Interface.DNS))
	b.WriteString("\n[Peer]\n")
	b.WriteString(fmt.Sprintf("PublicKey = %s\n", cfg.Peer.PublicKey))
	b.WriteString(fmt.Sprintf("PresharedKey = %s\n", cfg.Peer.PresharedKey))
	b.WriteString(fmt.Sprintf("Endpoint = %s\n", cfg.Peer.Endpoint))
	b.WriteString(fmt.Sprintf("AllowedIPs = %s\n", cfg.Peer.AllowedIPs))
	return b.String()
}

// ─────────────────────────────────────────────
// AI domain detection
// ─────────────────────────────────────────────

func loadAIDomains() map[string]*AIDomainEntry {
	domains := make(map[string]*AIDomainEntry)
	entries := []AIDomainEntry{
		// OpenAI
		{Domain: "api.openai.com", Service: "openai", Paths: []string{"/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/moderations", "/v1/assistants", "/v1/threads", "/v1/audio/transcriptions", "/v1/audio/speech", "/v1/images/generations", "/v1/files", "/v1/fine_tuning", "/v1/models"}},
		{Domain: "api.anthropic.com", Service: "anthropic", Paths: []string{"/v1/messages", "/v1/complete"}},
		{Domain: "generativelanguage.googleapis.com", Service: "google", Paths: []string{"/v1beta/models", "/v1/models"}},
		{Domain: "api.perplexity.ai", Service: "perplexity", Paths: []string{"/chat/completions"}},
		{Domain: "api.githubcopilot.com", Service: "copilot", Paths: []string{"/chat/completions", "/v1/chat/completions"}},
		{Domain: "api.cursor.com", Service: "cursor", Paths: []string{"/v1/chat/completions", "/chat/completions"}},
		{Domain: "api.windsurf.com", Service: "windsurf"},
		{Domain: "api.mistral.ai", Service: "mistral", Paths: []string{"/v1/chat/completions", "/v1/embeddings"}},
		{Domain: "api.deepseek.com", Service: "deepseek", Paths: []string{"/v1/chat/completions"}},
		{Domain: "api.deepseek.ai", Service: "deepseek", Paths: []string{"/v1/chat/completions"}},
		{Domain: "api.groq.com", Service: "groq", Paths: []string{"/openai/v1/chat/completions"}},
		{Domain: "api.together.xyz", Service: "together", Paths: []string{"/v1/chat/completions"}},
		{Domain: "api.fireworks.ai", Service: "fireworks", Paths: []string{"/v1/chat/completions"}},
		{Domain: "api.replicate.com", Service: "replicate", Paths: []string{"/v1/predictions"}},
		{Domain: "api.cohere.ai", Service: "cohere", Paths: []string{"/v1/generate", "/v1/embed", "/v1/chat"}},
		{Domain: "api.cohere.com", Service: "cohere", Paths: []string{"/v1/generate", "/v1/embed", "/v1/chat"}},
		{Domain: "api-inference.huggingface.co", Service: "huggingface", Paths: []string{"/models"}},
		{Domain: "router.huggingface.co", Service: "huggingface"},
		{Domain: "inference.deepspeed.ai", Service: "deepspeed"},
		{Domain: "api.cline.bot", Service: "cline"},
		{Domain: "api.continue.dev", Service: "continue"},
		{Domain: "api.getcontinuation.dev", Service: "continue"},
		{Domain: "api.codestory.ai", Service: "codestory"},
		{Domain: "api.sweep.dev", Service: "sweep"},
		{Domain: "api.gptengineer.app", Service: "gptengineer"},
		{Domain: "api.lovable.dev", Service: "lovable"},
		{Domain: "api.bolt.new", Service: "bolt"},
		{Domain: "api.v0.dev", Service: "v0"},
		{Domain: "api.devin.ai", Service: "devin"},
		{Domain: "api.factory.ai", Service: "factory"},
		{Domain: "api.poolside.ai", Service: "poolside"},
		{Domain: "api.magic.dev", Service: "magic"},
		// xAI
		{Domain: "api.x.ai", Service: "xai", Paths: []string{"/v1/chat/completions"}},
		{Domain: "api.grok.x", Service: "xai"},
		// Meta / Llama
		{Domain: "api.meta.ai", Service: "meta"},
		{Domain: "www.workplace.com", Service: "meta"},
		{Domain: "llama-api.meta.com", Service: "meta"},
		// Cloud provider AI endpoints
		{Domain: "bedrock-runtime.us-east-1.amazonaws.com", Service: "bedrock"},
		{Domain: "bedrock-runtime.us-west-2.amazonaws.com", Service: "bedrock"},
		{Domain: "bedrock-runtime.eu-west-1.amazonaws.com", Service: "bedrock"},
		{Domain: "bedrock.api.aws.dev", Service: "bedrock"},
		{Domain: "aiplatform.googleapis.com", Service: "vertex-ai", Paths: []string{"/v1/projects", "/v1beta1/projects"}},
		{Domain: "europe-west1-aiplatform.googleapis.com", Service: "vertex-ai"},
		{Domain: "us-central1-aiplatform.googleapis.com", Service: "vertex-ai"},
		{Domain: "api.openai.com.azure.com", Service: "azure-openai"},
		{Domain: "openai.azure.com", Service: "azure-openai"},
		// Ollama (local)
		{Domain: "localhost:11434", Service: "ollama", Paths: []string{"/api/chat", "/api/generate", "/api/embeddings"}},
		{Domain: "127.0.0.1:11434", Service: "ollama"},
		// vLLM
		{Domain: "api.vllm.ai", Service: "vllm"},
		// Other AI services
		{Domain: "api.jina.ai", Service: "jina"},
		{Domain: "api.writer.com", Service: "writer"},
		{Domain: "api.ai21.com", Service: "ai21"},
		{Domain: "api.synthesia.io", Service: "synthesia"},
		{Domain: "api.elevenlabs.io", Service: "elevenlabs"},
		{Domain: "api.runpod.ai", Service: "runpod"},
		{Domain: "api.modal.com", Service: "modal"},
		{Domain: "api.lambda.ai", Service: "lambda"},
		{Domain: "api.paperspace.com", Service: "paperspace"},
		{Domain: "inference.cerebras.ai", Service: "cerebras"},
		{Domain: "api.samba.ai", Service: "samba"},
		{Domain: "api.scale.com", Service: "scale"},
		{Domain: "api.labelbox.com", Service: "labelbox"},
	}
	for _, e := range entries {
		domains[e.Domain] = &e
	}
	return domains
}

func detectAIService(host, path string) (string, string, bool) {
	// Remove port from host if present
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	// Remove trailing dot
	host = strings.TrimSuffix(host, ".")

	// Check exact match first
	if entry, ok := aiDomains[host]; ok {
		if len(entry.Paths) > 0 && path != "" {
			for _, p := range entry.Paths {
				if strings.HasPrefix(path, p) {
					return entry.Service, entry.Domain, true
				}
			}
			return entry.Service, entry.Domain, true
		}
		return entry.Service, entry.Domain, true
	}

	// Check suffix match (for subdomains like xxx.openai.azure.com)
	for domain, entry := range aiDomains {
		if strings.HasSuffix(host, "."+domain) || host == domain {
			return entry.Service, entry.Domain, true
		}
	}

	return "", "", false
}

var aiContentPattern = regexp.MustCompile(`(?i)(chat/completions|v1/messages|v1/complete|api/chat|api/generate)`)

func isAIRequest(host, path, method string) bool {
	_, _, detected := detectAIService(host, path)
	return detected
}

// ─────────────────────────────────────────────
// Security Scanner integration
// ─────────────────────────────────────────────

func scanContent(content, context string) ([]Threat, error) {
	req := ScannerRequest{
		Content: content,
		Context: context,
	}
	body, _ := json.Marshal(req)
	resp, err := http.Post(scannerURL+"/scan", "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("scanner call: %w", err)
	}
	defer resp.Body.Close()
	var scanResp ScannerResponse
	if err := json.NewDecoder(resp.Body).Decode(&scanResp); err != nil {
		return nil, fmt.Errorf("scanner decode: %w", err)
	}
	return scanResp.Findings, nil
}

// ─────────────────────────────────────────────
// Guardrail API integration
// ─────────────────────────────────────────────

func sendGuardrailEvent(payload GuardrailEventPayload) error {
	body, _ := json.Marshal(payload)
	resp, err := http.Post(guardrailAPI+"/api/gateway/v1/agent/event", "application/json", bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("guardrail event: %w", err)
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, resp.Body)
	return nil
}

func sessionMLEnabled() bool {
	return sessionMLURL != "" && serviceAPIKey != ""
}

func classifyMLRisk(score float64) string {
	switch {
	case score >= 0.75:
		return "critical"
	case score >= 0.5:
		return "high"
	case score >= 0.3:
		return "medium"
	case score > 0:
		return "low"
	default:
		return "none"
	}
}

func parseRemoteIP(addr string) string {
	host, _, err := net.SplitHostPort(addr)
	if err == nil {
		return host
	}
	return addr
}

func nextActivityID(devicePubKey, service string, detectedAt time.Time) string {
	return fmt.Sprintf("%d-%s-%s", detectedAt.UnixNano(), shortKey(devicePubKey), service)
}

func collectRecentActivities(devicePubKey string, since time.Time) []AIActivity {
	state.mu.RLock()
	defer state.mu.RUnlock()

	activities := state.Activity[devicePubKey]
	if len(activities) == 0 {
		return nil
	}

	recent := make([]AIActivity, 0, len(activities))
	for _, activity := range activities {
		if activity.DetectedAt.Before(since) {
			continue
		}
		recent = append(recent, activity)
	}
	return recent
}

func buildSessionMLPayload(device *Device, activity AIActivity, recent []AIActivity) SessionMLAnalyzeRequest {
	requestCount := len(recent)
	if requestCount == 0 {
		requestCount = 1
		recent = []AIActivity{activity}
	}

	earliest := activity.DetectedAt
	pagesVisited := make([]string, 0, len(recent))
	recentActions := make([]map[string]interface{}, 0, len(recent))
	threatEvents := 0
	totalThreats := 0
	servicesSeen := make(map[string]struct{}, len(recent))

	for _, item := range recent {
		if item.DetectedAt.Before(earliest) {
			earliest = item.DetectedAt
		}
		pageKey := item.Domain
		if item.Path != "" {
			pageKey = item.Domain + item.Path
		}
		pagesVisited = append(pagesVisited, pageKey)
		servicesSeen[item.AIService] = struct{}{}

		eventType := "api_request"
		if len(item.Threats) > 0 {
			eventType = "api_error"
			threatEvents++
			totalThreats += len(item.Threats)
		}
		recentActions = append(recentActions, map[string]interface{}{
			"eventType": eventType,
			"service":   item.AIService,
			"domain":    item.Domain,
			"method":    item.Method,
			"threats":   len(item.Threats),
			"bytes":     item.ContentLen,
			"ts":        item.DetectedAt.Unix(),
		})
	}

	durationMin := activity.DetectedAt.Sub(earliest).Minutes()
	if durationMin < 1 {
		durationMin = 1
	}

	riskScore := 0.0
	if requestCount > 8 {
		riskScore += 0.2
	}
	if threatEvents > 0 {
		riskScore += 0.25
	}
	if totalThreats > 3 {
		riskScore += 0.2
	}
	if len(servicesSeen) > 2 {
		riskScore += 0.15
	}
	if activity.Method == "HTTPS" {
		riskScore += 0.05
	}
	if riskScore > 1 {
		riskScore = 1
	}

	userID := ""
	if device != nil {
		userID = device.Owner
		if userID == "" {
			userID = device.PublicKey
		}
	}

	return SessionMLAnalyzeRequest{
		SessionID:        activity.ActivityID,
		UserID:           userID,
		IP:               parseRemoteIP(activity.DeviceIP),
		RequestCount:     requestCount,
		DurationMin:      durationMin,
		CurrentRiskScore: riskScore,
		PagesVisited:     pagesVisited,
		RecentActions:    recentActions,
		ActionCount:      len(recentActions),
		IsVPN:            true,
		MFAVerified:      false,
		ConcurrentSess:   1,
	}
}

func callSessionML(reqBody SessionMLAnalyzeRequest) (*SessionMLAnalyzeResponse, error) {
	if !sessionMLEnabled() {
		return nil, nil
	}

	body, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("marshal session ml payload: %w", err)
	}

	req, err := http.NewRequest(http.MethodPost, sessionMLURL+"/api/analyze", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("new session ml request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+serviceAPIKey)

	client := &http.Client{Timeout: 2 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("session ml request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		io.Copy(io.Discard, resp.Body)
		return nil, fmt.Errorf("session ml status %d", resp.StatusCode)
	}

	var result SessionMLAnalyzeResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, fmt.Errorf("session ml decode: %w", err)
	}
	return &result, nil
}

func updateActivityMLScore(devicePubKey string, activityID string, result *SessionMLAnalyzeResponse) {
	if result == nil {
		return
	}

	state.mu.Lock()
	defer state.mu.Unlock()
	activities := state.Activity[devicePubKey]
	for i := len(activities) - 1; i >= 0; i-- {
		if activities[i].ActivityID != activityID {
			continue
		}
		activities[i].MLScore = result.Score
		activities[i].MLRisk = classifyMLRisk(result.Score)
		activities[i].MLReasons = append([]string(nil), result.Reasons...)
		state.Activity[devicePubKey] = activities
		go saveState()
		return
	}
}

func enqueueSessionMLAnalysis(device *Device, activity AIActivity) {
	if !sessionMLEnabled() {
		return
	}

	go func() {
		recent := collectRecentActivities(activity.DevicePubKey, activity.DetectedAt.Add(-30*time.Minute))
		payload := buildSessionMLPayload(device, activity, recent)
		result, err := callSessionML(payload)
		if err != nil {
			log.Printf("WARN session-ml analyze [%s]: %v", activity.ActivityID, err)
			return
		}
		updateActivityMLScore(activity.DevicePubKey, activity.ActivityID, result)
	}()
}

// ─────────────────────────────────────────────
// Transparent HTTP Proxy
// ─────────────────────────────────────────────

type proxyWriter struct {
	http.ResponseWriter
	statusCode int
	body       *bytes.Buffer
}

func (w *proxyWriter) WriteHeader(code int) {
	w.statusCode = code
	w.ResponseWriter.WriteHeader(code)
}

func (w *proxyWriter) Write(b []byte) (int, error) {
	if w.body != nil {
		w.body.Write(b)
	}
	return w.ResponseWriter.Write(b)
}

func newProxyWriter(w http.ResponseWriter, capture bool) *proxyWriter {
	pw := &proxyWriter{ResponseWriter: w, statusCode: http.StatusOK}
	if capture {
		pw.body = &bytes.Buffer{}
	}
	return pw
}

type proxyRequest struct {
	deviceIP string
}

func getVPNDevice(ip string) *Device {
	ip = parseRemoteIP(ip)
	state.mu.RLock()
	defer state.mu.RUnlock()
	for _, d := range state.Devices {
		if d.VPNIP == ip {
			return d
		}
	}
	return nil
}

func handleProxyRequest(w http.ResponseWriter, r *http.Request) {
	// Determine the source device from VPN IP
	device := getVPNDevice(r.RemoteAddr)
	devicePubKey := ""
	deviceName := ""
	deviceIP := parseRemoteIP(r.RemoteAddr)
	if device != nil {
		devicePubKey = device.PublicKey
		deviceName = device.Name
		if device.Blocked {
			http.Error(w, "Device blocked", http.StatusForbidden)
			return
		}
	}

	host := r.Host
	if host == "" {
		host = r.URL.Host
	}
	path := r.URL.Path
	isAI := isAIRequest(host, path, r.Method)

	// Read request body
	var reqBodyBytes []byte
	if isAI && r.Body != nil {
		reqBodyBytes, _ = io.ReadAll(r.Body)
		r.Body.Close()
		r.Body = io.NopCloser(bytes.NewReader(reqBodyBytes))
	}

	// Determine the upstream URL
	targetURL := r.URL
	if !targetURL.IsAbs() {
		targetURL = &url.URL{
			Scheme:   "http",
			Host:     host,
			Path:     path,
			RawQuery: r.URL.RawQuery,
		}
	}

	// Create outgoing request
	outReq, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL.String(), r.Body)
	if err != nil {
		http.Error(w, "Bad request", http.StatusBadRequest)
		return
	}

	// Copy headers
	for key, vals := range r.Header {
		for _, v := range vals {
			outReq.Header.Add(key, v)
		}
	}
	outReq.Header.Set("X-Forwarded-For", r.RemoteAddr)

	// Send the request upstream
	resp, err := http.DefaultTransport.RoundTrip(outReq)
	if err != nil {
		http.Error(w, "Upstream error", http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	// Copy response headers
	for key, vals := range resp.Header {
		for _, v := range vals {
			w.Header().Add(key, v)
		}
	}

	pw := newProxyWriter(w, isAI)
	pw.WriteHeader(resp.StatusCode)

	respBody, _ := io.ReadAll(resp.Body)
	pw.Write(respBody)

	// If it's an AI request, log the activity and scan content
	if isAI {
		aiService, aiDomain, _ := detectAIService(host, path)
		detectedAt := time.Now().UTC()
		activity := AIActivity{
			DevicePubKey: devicePubKey,
			DeviceName:   deviceName,
			DeviceIP:     deviceIP,
			Domain:       aiDomain,
			Path:         path,
			AIService:    aiService,
			Method:       r.Method,
			DetectedAt:   detectedAt,
			ContentLen:   len(reqBodyBytes) + len(respBody),
		}
		activity.ActivityID = nextActivityID(devicePubKey, aiService, detectedAt)

		// Scan content for threats (92 patterns)
		if len(reqBodyBytes) > 0 || len(respBody) > 0 {
			content := string(reqBodyBytes)
			if content == "" {
				content = string(respBody)
			}
			if threats, err := scanContent(content, fmt.Sprintf("mobile-vpn %s %s", aiService, path)); err == nil && len(threats) > 0 {
				activity.Threats = threats
				log.Printf("THREAT DETECTED [%s] %s via %s: %d threats", deviceName, aiService, aiDomain, len(threats))
			}
		}

		// Send event to Guardrail API
		go func() {
			event := GuardrailEventPayload{
				UserEmail:  fmt.Sprintf("mobile:%s", devicePubKey),
				ClientName: fmt.Sprintf("mobile-vpn-%s", aiService),
				Prompt:     string(reqBodyBytes),
				Response:   string(respBody),
				Model:      aiService,
				Status:     "ok",
				Source:     "mobile-vpn",
			}
			if err := sendGuardrailEvent(event); err != nil {
				log.Printf("WARN guardrail event: %v", err)
			}
		}()

		// Log activity
		state.mu.Lock()
		state.Activity[devicePubKey] = append(state.Activity[devicePubKey], activity)
		// Keep last 500 per device
		if len(state.Activity[devicePubKey]) > 500 {
			state.Activity[devicePubKey] = state.Activity[devicePubKey][len(state.Activity[devicePubKey])-500:]
		}
		state.Stats[aiService]++
		if device != nil {
			device.LastSeenAt = time.Now().UTC()
			device.ActivityCount++
		}
		state.mu.Unlock()
		go saveState()
		enqueueSessionMLAnalysis(device, activity)

		log.Printf("AI ACTIVITY [%s] %s -> %s (device: %s)", deviceName, r.Method, aiDomain, r.RemoteAddr)
	}
}

// ─────────────────────────────────────────────
// REST API handlers
// ─────────────────────────────────────────────

type APIResponse struct {
	Success bool        `json:"success"`
	Data    interface{} `json:"data,omitempty"`
	Error   string      `json:"error,omitempty"`
}

func jsonResponse(w http.ResponseWriter, status int, resp APIResponse) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(resp)
}

func handleHealth(w http.ResponseWriter, r *http.Request) {
	jsonResponse(w, http.StatusOK, APIResponse{Success: true, Data: map[string]interface{}{
		"status":   "ok",
		"devices":  len(state.Devices),
		"activity": len(state.Activity),
		"wgStatus": checkWGStatus(),
	}})
}

func checkWGStatus() string {
	cmd := exec.Command("wg", "show", wgInterface, "latest-handshakes")
	if err := cmd.Run(); err != nil {
		return "down"
	}
	return "up"
}

func handleEnrollDevice(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonResponse(w, http.StatusMethodNotAllowed, APIResponse{Error: "method not allowed"})
		return
	}

	var req EnrollmentRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		jsonResponse(w, http.StatusBadRequest, APIResponse{Error: "invalid request"})
		return
	}
	if req.Name == "" {
		req.Name = "Unnamed Device"
	}
	req.Platform = strings.ToLower(strings.TrimSpace(req.Platform))
	if req.Platform == "" {
		req.Platform = "unknown"
	}
	policy, err := validateRoutingPolicy(req.Platform, req.RoutingPolicy)
	if err != nil {
		jsonResponse(w, http.StatusBadRequest, APIResponse{Error: err.Error()})
		return
	}

	// Generate keys
	devicePriv, devicePub, err := generateKey()
	if err != nil {
		log.Printf("ERROR generate keys: %v", err)
		jsonResponse(w, http.StatusInternalServerError, APIResponse{Error: "key generation failed"})
		return
	}

	psk, err := generatePresharedKey()
	if err != nil {
		log.Printf("ERROR generate psk: %v", err)
		jsonResponse(w, http.StatusInternalServerError, APIResponse{Error: "preshared key failed"})
		return
	}

	serverPub, err := getServerPubKey()
	if err != nil {
		log.Printf("ERROR get server pubkey: %v", err)
		jsonResponse(w, http.StatusInternalServerError, APIResponse{Error: "server config error"})
		return
	}

	vpnIP := nextVPNIP()
	if vpnIP == "" {
		jsonResponse(w, http.StatusServiceUnavailable, APIResponse{Error: "no available IPs"})
		return
	}

	// Add to WireGuard
	if err := addPeer(devicePub, psk, vpnIP); err != nil {
		log.Printf("ERROR add peer: %v", err)
		jsonResponse(w, http.StatusInternalServerError, APIResponse{Error: "failed to add peer"})
		return
	}

	// Save to state
	device := &Device{
		PublicKey:     devicePub,
		PrivateKey:    devicePriv,
		PresharedKey:  psk,
		VPNIP:         vpnIP,
		Name:          req.Name,
		Owner:         req.Owner,
		Platform:      req.Platform,
		RoutingPolicy: policy,
		EnrolledAt:    time.Now().UTC(),
		Blocked:       false,
	}

	state.mu.Lock()
	state.Devices[devicePub] = device
	state.mu.Unlock()
	go saveState()

	// Generate config
	cfg := generateConfig(devicePriv, serverPub, psk, vpnIP, policy)
	textConfig := configForMobileApp(cfg)
	platformGuidance := buildPlatformGuidance(device.Platform, policy)

	jsonResponse(w, http.StatusOK, APIResponse{Success: true, Data: map[string]interface{}{
		"device":           device,
		"config":           cfg,
		"textConfig":       textConfig,
		"routingPolicy":    policy,
		"platformGuidance": platformGuidance,
	}})
}

func handleListDevices(w http.ResponseWriter, r *http.Request) {
	state.mu.RLock()
	devices := make([]*Device, 0, len(state.Devices))
	for _, d := range state.Devices {
		devices = append(devices, d)
	}
	state.mu.RUnlock()

	sort.Slice(devices, func(i, j int) bool {
		return devices[i].EnrolledAt.After(devices[j].EnrolledAt)
	})

	jsonResponse(w, http.StatusOK, APIResponse{Success: true, Data: map[string]interface{}{
		"devices": devices,
		"total":   len(devices),
	}})
}

func handleDeviceAction(w http.ResponseWriter, r *http.Request) {
	pubKey := strings.TrimPrefix(r.URL.Path, "/devices/")
	action := ""
	switch {
	case strings.HasSuffix(pubKey, "/routing-policy"):
		pubKey = strings.TrimSuffix(pubKey, "/routing-policy")
		action = "routing-policy"
	case strings.HasSuffix(pubKey, "/block"):
		pubKey = strings.TrimSuffix(pubKey, "/block")
		action = "block"
	case strings.HasSuffix(pubKey, "/unblock"):
		pubKey = strings.TrimSuffix(pubKey, "/unblock")
		action = "unblock"
	}

	state.mu.Lock()
	device, ok := state.Devices[pubKey]
	if !ok {
		state.mu.Unlock()
		jsonResponse(w, http.StatusNotFound, APIResponse{Error: "device not found"})
		return
	}

	switch {
	case action == "routing-policy":
		if r.Method != http.MethodPatch {
			state.mu.Unlock()
			jsonResponse(w, http.StatusMethodNotAllowed, APIResponse{Error: "method not allowed"})
			return
		}
		state.mu.Unlock()

		var req RoutingPolicyUpdateRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			jsonResponse(w, http.StatusBadRequest, APIResponse{Error: "invalid request"})
			return
		}
		policy, err := validateRoutingPolicy(device.Platform, req.RoutingPolicy)
		if err != nil {
			jsonResponse(w, http.StatusBadRequest, APIResponse{Error: err.Error()})
			return
		}

		state.mu.Lock()
		device, ok = state.Devices[pubKey]
		if !ok {
			state.mu.Unlock()
			jsonResponse(w, http.StatusNotFound, APIResponse{Error: "device not found"})
			return
		}
		device.RoutingPolicy = policy
		log.Printf("UPDATED routing policy for device %s (%s): mode=%s", device.Name, shortKey(pubKey), policy.Mode)
		state.mu.Unlock()
		go saveState()
		jsonResponse(w, http.StatusOK, APIResponse{Success: true, Data: map[string]interface{}{
			"device":           device,
			"routingPolicy":    policy,
			"platformGuidance": buildPlatformGuidance(device.Platform, policy),
		}})
		return
	case action == "block":
		device.Blocked = true
		log.Printf("BLOCKED device %s (%s)", device.Name, shortKey(pubKey))
	case action == "unblock":
		device.Blocked = false
		log.Printf("UNBLOCKED device %s (%s)", device.Name, shortKey(pubKey))
	case r.Method == http.MethodDelete:
		delete(state.Devices, pubKey)
		delete(state.Activity, pubKey)
		state.mu.Unlock()
		go removePeer(pubKey)
		go saveState()
		jsonResponse(w, http.StatusOK, APIResponse{Success: true})
		return
	default:
		state.mu.Unlock()
		jsonResponse(w, http.StatusOK, APIResponse{Success: true, Data: map[string]interface{}{
			"device":           device,
			"routingPolicy":    device.RoutingPolicy,
			"platformGuidance": buildPlatformGuidance(device.Platform, device.RoutingPolicy),
		}})
		return
	}
	state.mu.Unlock()
	go saveState()
	jsonResponse(w, http.StatusOK, APIResponse{Success: true, Data: device})
}

func handleActivity(w http.ResponseWriter, r *http.Request) {
	devicePubKey := r.URL.Query().Get("device")

	state.mu.RLock()
	defer state.mu.RUnlock()

	type activityEntry struct {
		AIActivity
		DeviceInfo *Device `json:"deviceInfo,omitempty"`
	}

	var result []activityEntry
	if devicePubKey != "" {
		for _, a := range state.Activity[devicePubKey] {
			entry := activityEntry{AIActivity: a}
			if d, ok := state.Devices[devicePubKey]; ok {
				entry.DeviceInfo = d
			}
			result = append(result, entry)
		}
	} else {
		for pubKey, activities := range state.Activity {
			d := state.Devices[pubKey]
			for _, a := range activities {
				result = append(result, activityEntry{AIActivity: a, DeviceInfo: d})
			}
		}
	}

	// Sort by time descending
	sort.Slice(result, func(i, j int) bool {
		return result[i].DetectedAt.After(result[j].DetectedAt)
	})

	// Limit to last 200
	if len(result) > 200 {
		result = result[:200]
	}

	jsonResponse(w, http.StatusOK, APIResponse{Success: true, Data: map[string]interface{}{
		"activity": result,
		"total":    len(result),
	}})
}

func handleStats(w http.ResponseWriter, r *http.Request) {
	state.mu.RLock()
	defer state.mu.RUnlock()

	type serviceStat struct {
		Service string `json:"service"`
		Count   int    `json:"count"`
	}
	var services []serviceStat
	for svc, count := range state.Stats {
		services = append(services, serviceStat{Service: svc, Count: count})
	}
	sort.Slice(services, func(i, j int) bool {
		return services[i].Count > services[j].Count
	})

	deviceCount := len(state.Devices)
	activeCount := 0
	now := time.Now().UTC()
	for _, d := range state.Devices {
		if now.Sub(d.LastSeenAt) < 30*time.Minute {
			activeCount++
		}
	}

	totalActivity := 0
	for _, acts := range state.Activity {
		totalActivity += len(acts)
	}

	jsonResponse(w, http.StatusOK, APIResponse{Success: true, Data: map[string]interface{}{
		"totalDevices":  deviceCount,
		"activeDevices": activeCount,
		"totalActivity": totalActivity,
		"services":      services,
	}})
}

// ─────────────────────────────────────────────
// SNI-based HTTPS detection (via iptables + capture)
// ─────────────────────────────────────────────

func startSNICapture() {
	// Listen for TLS connections redirected from iptables
	// This captures the SNI from the ClientHello before forwarding
	ln, err := net.Listen("tcp", ":9444")
	if err != nil {
		log.Printf("WARN SNI listener on :9444: %v (HTTPS detection limited to DNS)", err)
		return
	}
	log.Printf("SNI capture listening on :9444")
	for {
		conn, err := ln.Accept()
		if err != nil {
			continue
		}
		go handleSNIConnection(conn)
	}
}

func handleSNIConnection(client net.Conn) {
	defer client.Close()
	client.SetDeadline(time.Now().Add(10 * time.Second))

	// Read the first bytes (TLS ClientHello) to extract SNI
	buf := make([]byte, 4096)
	n, err := client.Read(buf)
	if err != nil || n < 5 {
		return
	}

	sni := extractSNI(buf[:n])
	if sni != "" {
		if service, domain, ok := detectAIService(sni, ""); ok {
			device := getVPNDevice(client.RemoteAddr().String())
			devicePubKey := ""
			deviceName := ""
			if device != nil {
				devicePubKey = device.PublicKey
				deviceName = device.Name
			}

			detectedAt := time.Now().UTC()
			activity := AIActivity{
				DevicePubKey: devicePubKey,
				DeviceName:   deviceName,
				DeviceIP:     parseRemoteIP(client.RemoteAddr().String()),
				Domain:       domain,
				Path:         "TLS SNI",
				AIService:    service,
				Method:       "HTTPS",
				DetectedAt:   detectedAt,
			}
			activity.ActivityID = nextActivityID(devicePubKey, service, detectedAt)

			log.Printf("HTTPS AI [%s] %s -> %s (SNI: %s)", deviceName, service, domain, sni)

			state.mu.Lock()
			state.Activity[devicePubKey] = append(state.Activity[devicePubKey], activity)
			if len(state.Activity[devicePubKey]) > 500 {
				state.Activity[devicePubKey] = state.Activity[devicePubKey][len(state.Activity[devicePubKey])-500:]
			}
			state.Stats[service]++
			if device != nil {
				device.LastSeenAt = time.Now().UTC()
				device.ActivityCount++
			}
			state.mu.Unlock()
			go saveState()
			enqueueSessionMLAnalysis(device, activity)

			go func() {
				event := GuardrailEventPayload{
					UserEmail:  fmt.Sprintf("mobile:%s", devicePubKey),
					ClientName: fmt.Sprintf("mobile-vpn-%s", service),
					Model:      service,
					Status:     "sni-detected",
					Source:     "mobile-vpn-sni",
				}
				sendGuardrailEvent(event)
			}()
		}
	}

	// Forward to actual destination
	// The connection was intercepted via iptables REDIRECT, so we need to
	// connect to the original destination. In a full implementation,
	// we'd use SO_ORIGINAL_DST to get the real target.
	// For now, we drop the connection after logging (no MITM for HTTPS without CA)
	if _, _, ok := detectAIService(sni, ""); ok {
		log.Printf("HTTPS block/monitor: %s -> %s (requires MITM CA for full inspection)", client.RemoteAddr().String(), sni)
	}
}

func extractSNI(data []byte) string {
	// Parse TLS ClientHello to extract SNI
	if len(data) < 5 || data[0] != 0x16 {
		return ""
	}
	// TLS record type 0x16 = Handshake
	// Skip to handshake type (offset 5)
	if len(data) < 6 {
		return ""
	}
	if data[5] != 0x01 {
		// Not a ClientHello
		return ""
	}

	// ClientHello format:
	//   1 byte  handshake type
	//   3 bytes length
	//   2 bytes version
	//   32 bytes random
	//   session ID length + session ID
	//   cipher suites length + cipher suites
	//   compression methods length + compression methods
	//   extensions length + extensions

	pos := 6 + 4 // handshake type (1) + length (3) = 4
	if pos+2 > len(data) {
		return ""
	}
	pos += 2  // skip version (2)
	pos += 32 // skip random (32)

	if pos > len(data) {
		return ""
	}
	sessionIDLen := int(data[pos])
	pos++
	pos += sessionIDLen
	if pos+2 > len(data) {
		return ""
	}

	cipherLen := (int(data[pos]) << 8) | int(data[pos+1])
	pos += 2 + cipherLen
	if pos > len(data) {
		return ""
	}

	compLen := int(data[pos])
	pos++

	pos += compLen
	if pos+2 > len(data) || pos+2 < pos {
		return ""
	}

	extLen := (int(data[pos]) << 8) | int(data[pos+1])
	pos += 2
	end := pos + extLen
	if end > len(data) {
		end = len(data)
	}

	for pos+4 <= end {
		extType := (int(data[pos]) << 8) | int(data[pos+1])
		extLen := (int(data[pos+2]) << 8) | int(data[pos+3])
		pos += 4
		if extType == 0x0000 { // SNI extension
			if pos+2 > end {
				break
			}
			_ = (int(data[pos]) << 8) | int(data[pos+1])
			pos += 2
			if pos+3 > end {
				break
			}
			// SNI list has: 1 byte type (0 = hostname) + 2 bytes length + name
			sniEntryType := data[pos]
			sniEntryLen := (int(data[pos+1]) << 8) | int(data[pos+2])
			pos += 3
			if sniEntryType == 0x00 && pos+sniEntryLen <= end {
				return string(data[pos : pos+sniEntryLen])
			}
		}
		pos += extLen
	}
	return ""
}

// ─────────────────────────────────────────────
// iptables setup
// ─────────────────────────────────────────────

func setupIPTables() error {
	cmds := [][]string{
		{"iptables", "-t", "nat", "-A", "POSTROUTING", "-s", vpnSubnet, "-o", "eth0", "-j", "MASQUERADE"},
		{"iptables", "-A", "FORWARD", "-i", wgInterface, "-j", "ACCEPT"},
		{"iptables", "-A", "FORWARD", "-o", wgInterface, "-j", "ACCEPT"},
		{"iptables", "-A", "FORWARD", "-i", wgInterface, "-o", wgInterface, "-j", "ACCEPT"},
		// Redirect HTTP traffic to the transparent proxy
		{"iptables", "-t", "nat", "-A", "PREROUTING", "-i", wgInterface, "-p", "tcp", "--dport", "80", "-j", "REDIRECT", "--to-port", proxyPort},
		// Redirect HTTPS traffic to SNI capture (for AI domain detection)
		{"iptables", "-t", "nat", "-A", "PREROUTING", "-i", wgInterface, "-p", "tcp", "--dport", "443", "-j", "REDIRECT", "--to-port", "9444"},
	}
	for _, c := range cmds {
		if out, err := exec.Command(c[0], c[1:]...).CombinedOutput(); err != nil {
			log.Printf("WARN iptables: %s %v: %s", c[1], err, string(out))
		}
	}
	log.Printf("iptables NAT + forwarding rules configured")
	return nil
}

func cleanupIPTables() {
	cmds := [][]string{
		{"iptables", "-t", "nat", "-D", "POSTROUTING", "-s", vpnSubnet, "-o", "eth0", "-j", "MASQUERADE"},
		{"iptables", "-D", "FORWARD", "-i", wgInterface, "-j", "ACCEPT"},
		{"iptables", "-D", "FORWARD", "-o", wgInterface, "-j", "ACCEPT"},
		{"iptables", "-D", "FORWARD", "-i", wgInterface, "-o", wgInterface, "-j", "ACCEPT"},
		{"iptables", "-t", "nat", "-D", "PREROUTING", "-i", wgInterface, "-p", "tcp", "--dport", "80", "-j", "REDIRECT", "--to-port", proxyPort},
		{"iptables", "-t", "nat", "-D", "PREROUTING", "-i", wgInterface, "-p", "tcp", "--dport", "443", "-j", "REDIRECT", "--to-port", "9444"},
	}
	for _, c := range cmds {
		exec.Command(c[0], c[1:]...).Run()
	}
	log.Printf("iptables rules cleaned up")
}

// ─────────────────────────────────────────────
// WireGuard config file management
// ─────────────────────────────────────────────

func writeWGConfig() error {
	if err := os.MkdirAll(filepath.Dir(configFile), 0755); err != nil {
		return err
	}

	// Read existing config if any
	existing := ""
	if b, err := os.ReadFile(configFile); err == nil {
		existing = string(b)
	}

	state.mu.RLock()
	defer state.mu.RUnlock()

	var b strings.Builder
	b.WriteString("[Interface]\n")
	b.WriteString(fmt.Sprintf("Address = %s/24\n", vpnServerIP))
	b.WriteString(fmt.Sprintf("PrivateKey = %s\n\n", getServerPrivKey()))
	b.WriteString("# PreUp = iptables rules handled by mobile-vpn service\n")
	b.WriteString("PostUp = sysctl -w net.ipv4.ip_forward=1\n")

	for _, d := range state.Devices {
		b.WriteString(fmt.Sprintf("\n# %s (%s)\n", d.Name, d.Platform))
		b.WriteString("[Peer]\n")
		b.WriteString(fmt.Sprintf("PublicKey = %s\n", d.PublicKey))
		b.WriteString(fmt.Sprintf("PresharedKey = %s\n", d.PresharedKey))
		b.WriteString(fmt.Sprintf("AllowedIPs = %s/32\n", d.VPNIP))
		if d.Blocked {
			b.WriteString("# BLOCKED\n")
		}
	}

	newConfig := b.String()
	if newConfig != existing {
		if err := os.WriteFile(configFile, []byte(newConfig), 0644); err != nil {
			return err
		}
		log.Printf("WireGuard config written (%d peers)", len(state.Devices))
	}
	return nil
}

var serverPrivKey string

func getServerPrivKey() string {
	if serverPrivKey != "" {
		return serverPrivKey
	}
	cmd := exec.Command("wg", "show", wgInterface, "private-key")
	out, err := cmd.Output()
	if err != nil {
		log.Printf("WARN get server privkey: %v, generating new key", err)
		priv, _, err := generateKey()
		if err != nil {
			log.Fatalf("FATAL generate server key: %v", err)
		}
		serverPrivKey = priv
		return priv
	}
	serverPrivKey = strings.TrimSpace(string(out))
	return serverPrivKey
}

// ─────────────────────────────────────────────
// Periodic cleanup
// ─────────────────────────────────────────────

func periodicCleanup() {
	ticker := time.NewTicker(cleanupInterval)
	for range ticker.C {
		log.Printf("Running periodic cleanup...")
		state.mu.Lock()
		now := time.Now().UTC()
		for pubKey, device := range state.Devices {
			// Remove devices that haven't been seen in 30 days and are inactive
			if device.EnrolledAt.Add(30*24*time.Hour).Before(now) && device.LastSeenAt.IsZero() {
				log.Printf("Cleanup: removing inactive device %s (%s)", device.Name, pubKey[:16])
				delete(state.Devices, pubKey)
				delete(state.Activity, pubKey)
				go removePeer(pubKey)
			}
		}
		state.mu.Unlock()
		go saveState()
		go writeWGConfig()
	}
}

// ─────────────────────────────────────────────
// Router
// ─────────────────────────────────────────────

func router() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", handleHealth)
	mux.HandleFunc("/devices", func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodGet:
			handleListDevices(w, r)
		case http.MethodPost:
			handleEnrollDevice(w, r)
		default:
			jsonResponse(w, http.StatusMethodNotAllowed, APIResponse{Error: "method not allowed"})
		}
	})
	mux.HandleFunc("/devices/", handleDeviceAction)
	mux.HandleFunc("/activity", handleActivity)
	mux.HandleFunc("/stats", handleStats)
	return withCORS(mux)
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// ─────────────────────────────────────────────
// Initial WireGuard setup
// ─────────────────────────────────────────────

func ensureWireGuard() error {
	// Check if wg interface exists
	cmd := exec.Command("wg", "show", wgInterface)
	if err := cmd.Run(); err != nil {
		log.Printf("Interface %s not found, attempting wg-quick up...", wgInterface)
		if err := wgQuickUp(); err != nil {
			return fmt.Errorf("wg-quick up failed: %w", err)
		}
	}
	log.Printf("WireGuard interface %s is up", wgInterface)
	return nil
}

// ─────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────

func main() {
	log.SetFlags(log.LstdFlags | log.Lshortfile)
	log.Printf("=== Guardrail Mobile VPN Service ===")
	log.Printf("Server public IP: %s", serverPublicIP)

	// Load state
	loadState()

	// Ensure WireGuard is running
	if err := ensureWireGuard(); err != nil {
		log.Printf("WARN WireGuard setup: %v (will continue without WG)", err)
	}

	// Setup iptables
	if err := setupIPTables(); err != nil {
		log.Printf("WARN iptables setup: %v", err)
	}

	// Write config
	go writeWGConfig()

	// Start SNI capture
	go startSNICapture()

	// Start periodic cleanup
	go periodicCleanup()

	// Start HTTP proxy
	proxyServer := &http.Server{
		Addr:    ":" + proxyPort,
		Handler: http.HandlerFunc(handleProxyRequest),
	}
	go func() {
		log.Printf("HTTP proxy listening on :%s", proxyPort)
		if err := proxyServer.ListenAndServe(); err != nil {
			log.Fatalf("Proxy server error: %v", err)
		}
	}()

	// Start management API
	mgmtServer := &http.Server{
		Addr:    ":" + mgmtPort,
		Handler: router(),
	}
	go func() {
		log.Printf("Management API listening on :%s", mgmtPort)
		if err := mgmtServer.ListenAndServe(); err != nil {
			log.Fatalf("Management server error: %v", err)
		}
	}()

	// Graceful shutdown
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	<-sigCh
	log.Printf("Shutting down...")
	cleanupIPTables()
	saveState()
	wgQuickDown()
	log.Printf("Goodbye")
}
