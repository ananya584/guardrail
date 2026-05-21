package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestDefaultRoutingPolicyAndroidAvoidsFullTunnel(t *testing.T) {
	policy := normalizeRoutingPolicy("android", nil)

	if policy.Mode != "split_cidr" {
		t.Fatalf("expected split_cidr mode, got %q", policy.Mode)
	}
	if !policy.RequiresPlatformScope {
		t.Fatalf("expected android default to require platform scope guidance")
	}

	expected := []string{"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"}
	if !reflect.DeepEqual(policy.AllowedCIDRs, expected) {
		t.Fatalf("expected allowed CIDRs %v, got %v", expected, policy.AllowedCIDRs)
	}
}

func TestNormalizeRoutingPolicyFullTunnelMustBeExplicit(t *testing.T) {
	policy := normalizeRoutingPolicy("ios", &RoutingPolicy{Mode: "full_tunnel"})

	expected := []string{"0.0.0.0/0", "::/0"}
	if !reflect.DeepEqual(policy.AllowedCIDRs, expected) {
		t.Fatalf("expected full tunnel CIDRs %v, got %v", expected, policy.AllowedCIDRs)
	}
}

func TestNormalizeRoutingPolicySanitizesAndDeduplicatesCIDRs(t *testing.T) {
	policy := normalizeRoutingPolicy("android", &RoutingPolicy{
		Mode:         "split_cidr",
		AllowedCIDRs: []string{" 10.0.0.0/8 ", "bad-value", "10.0.0.0/8", "192.168.0.0/16"},
	})

	expected := []string{"10.0.0.0/8", "192.168.0.0/16"}
	if !reflect.DeepEqual(policy.AllowedCIDRs, expected) {
		t.Fatalf("expected sanitized CIDRs %v, got %v", expected, policy.AllowedCIDRs)
	}
}

func TestGenerateConfigUsesPolicyAllowedCIDRs(t *testing.T) {
	cfg := generateConfig("priv", "pub", "psk", "10.254.0.22", RoutingPolicy{
		Mode:         "split_cidr",
		AllowedCIDRs: []string{"10.0.0.0/8", "192.168.0.0/16"},
	})

	if strings.Contains(cfg.Peer.AllowedIPs, "0.0.0.0/0") {
		t.Fatalf("expected generated config to avoid implicit full tunnel, got %q", cfg.Peer.AllowedIPs)
	}
	if cfg.Peer.AllowedIPs != "10.0.0.0/8, 192.168.0.0/16" {
		t.Fatalf("unexpected allowed IPs: %q", cfg.Peer.AllowedIPs)
	}
}

func TestValidateRoutingPolicyRejectsConflictingApplicationLists(t *testing.T) {
	_, err := validateRoutingPolicy("android", &RoutingPolicy{
		Mode:                 "managed_apps",
		IncludedApplications: []string{"com.example.one"},
		ExcludedApplications: []string{"com.example.two"},
	})
	if err == nil {
		t.Fatalf("expected conflicting application lists to fail validation")
	}
}

func TestBuildPlatformGuidanceAndroidManagedApps(t *testing.T) {
	guidance := buildPlatformGuidance("android", RoutingPolicy{
		Mode:                  "managed_apps",
		IncludedApplications:  []string{"com.quamin.guardrail"},
		AllowedCIDRs:          []string{"10.0.0.0/8"},
		RequiresPlatformScope: true,
	})

	if !guidance.SupportsPerAppVPN {
		t.Fatalf("expected android guidance to support per-app VPN")
	}
	if !guidance.CanUseWireGuardConfig {
		t.Fatalf("expected android transport config to remain usable")
	}
	if len(guidance.OperatorSteps) == 0 {
		t.Fatalf("expected operator steps in guidance")
	}
}

func TestBuildPlatformGuidanceIOSAppScopeRequiresMDM(t *testing.T) {
	guidance := buildPlatformGuidance("ios", RoutingPolicy{
		Mode:                  "ai_only",
		AssociatedDomains:     []string{"api.openai.com"},
		RequiresPlatformScope: true,
	})

	if !guidance.RequiresMDMOrNE {
		t.Fatalf("expected iOS app-scoped guidance to require MDM or Network Extension")
	}
	if guidance.CanUseWireGuardConfig {
		t.Fatalf("expected iOS app-scoped guidance to reject WireGuard-only configuration")
	}
}

func TestBuildSessionMLPayloadFromRecentActivity(t *testing.T) {
	now := time.Unix(1710000000, 0).UTC()
	device := &Device{PublicKey: "pub-ml", Owner: "owner-1"}
	recent := []AIActivity{
		{
			ActivityID: "a1",
			Domain:     "api.openai.com",
			Path:       "/v1/chat/completions",
			AIService:  "openai",
			Method:     "POST",
			DetectedAt: now.Add(-2 * time.Minute),
			ContentLen: 120,
		},
		{
			ActivityID: "a2",
			Domain:     "api.anthropic.com",
			Path:       "/v1/messages",
			AIService:  "anthropic",
			Method:     "POST",
			DetectedAt: now,
			ContentLen: 240,
			Threats:    []Threat{{PatternID: "x"}},
		},
	}

	payload := buildSessionMLPayload(device, recent[1], recent)

	if payload.SessionID != "a2" {
		t.Fatalf("expected session id a2, got %q", payload.SessionID)
	}
	if payload.RequestCount != 2 {
		t.Fatalf("expected request count 2, got %d", payload.RequestCount)
	}
	if payload.DurationMin < 1.9 {
		t.Fatalf("expected duration around 2 minutes, got %f", payload.DurationMin)
	}
	if len(payload.PagesVisited) != 2 {
		t.Fatalf("expected pages visited to include two items, got %v", payload.PagesVisited)
	}
	if payload.CurrentRiskScore <= 0 {
		t.Fatalf("expected non-zero risk score from threat activity")
	}
}

func TestCallSessionMLUsesBearerAuth(t *testing.T) {
	originalURL := sessionMLURL
	originalKey := serviceAPIKey
	t.Cleanup(func() {
		sessionMLURL = originalURL
		serviceAPIKey = originalKey
	})

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Fatalf("expected bearer auth, got %q", got)
		}
		if r.URL.Path != "/api/analyze" {
			t.Fatalf("unexpected path %q", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"score":0.61,"reasons":["ML: unusual session behavior detected"],"model":"default"}`))
	}))
	defer server.Close()

	sessionMLURL = server.URL
	serviceAPIKey = "test-key"

	result, err := callSessionML(SessionMLAnalyzeRequest{SessionID: "abc", RequestCount: 2, DurationMin: 1})
	if err != nil {
		t.Fatalf("callSessionML returned error: %v", err)
	}
	if result == nil || result.Score != 0.61 {
		t.Fatalf("unexpected result: %#v", result)
	}
}

func TestHandleDeviceActionUpdatesRoutingPolicy(t *testing.T) {
	originalState := state
	state = &State{
		Devices: map[string]*Device{
			"pub-1": {
				PublicKey: "pub-1",
				Name:      "Pixel",
				Platform:  "android",
				RoutingPolicy: RoutingPolicy{
					Mode:         "split_cidr",
					AllowedCIDRs: []string{"10.0.0.0/8"},
				},
			},
		},
		Activity: make(map[string][]AIActivity),
		Stats:    make(map[string]int),
	}
	t.Cleanup(func() {
		state = originalState
	})

	req := httptest.NewRequest(http.MethodPatch, "/devices/pub-1/routing-policy", strings.NewReader(`{
		"routingPolicy": {
			"mode": "managed_apps",
			"includedApplications": ["com.quamin.guardrail"]
		}
	}`))
	rec := httptest.NewRecorder()

	handleDeviceAction(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d body=%s", rec.Code, rec.Body.String())
	}

	var resp APIResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if !resp.Success {
		t.Fatalf("expected success response, got body=%s", rec.Body.String())
	}
	data, ok := resp.Data.(map[string]interface{})
	if !ok {
		t.Fatalf("expected map response data, got %#v", resp.Data)
	}
	if _, ok := data["platformGuidance"]; !ok {
		t.Fatalf("expected platformGuidance in response, got %#v", data)
	}

	device := state.Devices["pub-1"]
	if device.RoutingPolicy.Mode != "managed_apps" {
		t.Fatalf("expected managed_apps mode, got %q", device.RoutingPolicy.Mode)
	}
	if !reflect.DeepEqual(device.RoutingPolicy.IncludedApplications, []string{"com.quamin.guardrail"}) {
		t.Fatalf("unexpected included apps: %v", device.RoutingPolicy.IncludedApplications)
	}
}

func TestHandleDeviceActionRejectsInvalidRoutingPolicy(t *testing.T) {
	originalState := state
	state = &State{
		Devices: map[string]*Device{
			"pub-2": {
				PublicKey: "pub-2",
				Name:      "iPhone",
				Platform:  "ios",
				RoutingPolicy: RoutingPolicy{
					Mode:         "split_cidr",
					AllowedCIDRs: []string{"10.0.0.0/8"},
				},
			},
		},
		Activity: make(map[string][]AIActivity),
		Stats:    make(map[string]int),
	}
	t.Cleanup(func() {
		state = originalState
	})

	req := httptest.NewRequest(http.MethodPatch, "/devices/pub-2/routing-policy", strings.NewReader(`{
		"routingPolicy": {
			"mode": "managed_apps"
		}
	}`))
	rec := httptest.NewRecorder()

	handleDeviceAction(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400, got %d body=%s", rec.Code, rec.Body.String())
	}
	if state.Devices["pub-2"].RoutingPolicy.Mode != "split_cidr" {
		t.Fatalf("expected existing routing policy to remain unchanged, got %q", state.Devices["pub-2"].RoutingPolicy.Mode)
	}
}
