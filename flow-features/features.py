import math
from typing import Any

# Network-flow features extracted from proxy session data
FLOW_FEATURE_COLS = [
    "request_bytes",
    "response_bytes",
    "total_bytes",
    "session_duration_sec",
    "request_count",
    "burst_count",
    "avg_inter_arrival_ms",
    "max_burst_size",
    "tls_version_score",
    "sni_present",
    "sni_entropy",
    "tls_cipher_count",
    "dns_query_count",
    "dns_nxdomain_rate",
    "dns_entropy",
    "domain_entropy",
    "hour_of_day_sin",
    "hour_of_day_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "app_name_known",
    "is_ai_domain",
    "port_443",
    "port_80",
    "method_get",
    "method_post",
    "ua_present",
]

SEQUENCE_LENGTH = 10


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    s = s.lower()
    length = len(s)
    freq: dict[str, int] = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    entropy = 0.0
    for count in freq.values():
        p = count / length
        if p > 0:
            entropy -= p * math.log2(p)
    return round(entropy, 4)


def _tls_version_score(tls_version: str | None) -> float:
    if not tls_version:
        return 1.0
    tls_version = tls_version.lower().strip()
    if tls_version in ("1.3", "tls 1.3", "tlsv1.3", "772"):
        return 1.0
    if tls_version in ("1.2", "tls 1.2", "tlsv1.2", "771"):
        return 0.9
    if tls_version in ("1.1", "tls 1.1", "tlsv1.1", "770"):
        return 0.6
    if tls_version in ("1.0", "tls 1.0", "tlsv1.0", "769"):
        return 0.3
    return 0.5


def extract_flow_features(session: dict[str, Any]) -> list[dict[str, float]]:
    """
    Convert raw proxy session events into sequential network-flow feature vectors.

    Expected session structure:
    {
        "events": [
            {
                "requestBytes": 1234,
                "responseBytes": 5678,
                "timestamp": "2026-05-20T10:00:00.000Z",
                "tlsVersion": "1.3",
                "sni": "api.openai.com",
                "dnsQueries": [{"domain": "...", "nxdomain": false}, ...],
                "domain": "api.openai.com",
                "appName": "ChatGPT",
                "method": "POST",
                "port": 443,
                "userAgent": "..."
            },
            ...
        ]
    }
    """
    events = session.get("events", [])
    if not events:
        return _default_features()

    import datetime
    now = datetime.datetime.now()
    hour_sin = math.sin(2 * math.pi * now.hour / 24)
    hour_cos = math.cos(2 * math.pi * now.hour / 24)
    day_sin = math.sin(2 * math.pi * now.weekday() / 7)
    day_cos = math.cos(2 * math.pi * now.weekday() / 7)
    is_weekend = 1.0 if now.weekday() >= 5 else 0.0

    features: list[dict[str, float]] = []
    timestamps: list[float] = []
    dns_nxdomain_count = 0
    dns_total = 0
    all_domains: list[str] = []
    all_snis: list[str] = []

    for event in events:
        req_bytes = float(event.get("requestBytes", 0))
        resp_bytes = float(event.get("responseBytes", 0))
        total = req_bytes + resp_bytes

        ts_str = event.get("timestamp", "")
        ts = 0.0
        if ts_str:
            try:
                ts = datetime.datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
            except (ValueError, AttributeError):
                ts = 0.0
        timestamps.append(ts)

        # TLS features
        tls_ver = event.get("tlsVersion", "")
        tls_score = _tls_version_score(tls_ver) if tls_ver else 1.0
        sni = event.get("sni", "") or ""
        if sni:
            all_snis.append(sni)
        sni_present = 1.0 if sni else 0.0
        tls_cipher_count = float(event.get("cipherCount", 0))

        # DNS features (aggregated across session, same value per event)
        dns_queries = event.get("dnsQueries", []) or []
        if dns_queries:
            for dq in dns_queries:
                dns_total += 1
                domain = dq.get("domain", "") or ""
                if domain:
                    all_domains.append(domain)
                if dq.get("nxdomain"):
                    dns_nxdomain_count += 1
        dns_q_count = float(len(dns_queries))
        dns_nx_rate = dns_nxdomain_count / max(dns_total, 1)

        # DNS entropy: unique TLDs / total queries
        dns_domains_in_event = [dq.get("domain", "") for dq in dns_queries if dq.get("domain")]
        dns_entropy_val = _shannon_entropy("".join(dns_domains_in_event)) if dns_domains_in_event else 0.0

        # Domain entropy
        domain = event.get("domain", "") or ""
        dom_entropy = _shannon_entropy(domain) if domain else 0.0

        # App and traffic features
        app_name = event.get("appName", "") or ""
        app_known = 1.0 if app_name else 0.0
        is_ai = 1.0 if domain else 0.0
        port = int(event.get("port", 0))
        is_443 = 1.0 if port == 443 else 0.0
        is_80 = 1.0 if port == 80 else 0.0
        method = event.get("method", "GET") or "GET"
        is_get = 1.0 if method.upper() == "GET" else 0.0
        is_post = 1.0 if method.upper() == "POST" else 0.0
        ua = event.get("userAgent", "") or ""
        ua_present = 1.0 if ua else 0.0

        features.append({
            "request_bytes": req_bytes,
            "response_bytes": resp_bytes,
            "total_bytes": total,
            "session_duration_sec": 0.0,
            "request_count": 1.0,
            "burst_count": 0.0,
            "avg_inter_arrival_ms": 0.0,
            "max_burst_size": 0.0,
            "tls_version_score": tls_score,
            "sni_present": sni_present,
            "sni_entropy": _shannon_entropy(sni) if sni else 0.0,
            "tls_cipher_count": tls_cipher_count,
            "dns_query_count": dns_q_count,
            "dns_nxdomain_rate": round(dns_nx_rate, 4),
            "dns_entropy": round(dns_entropy_val, 4),
            "domain_entropy": dom_entropy,
            "hour_of_day_sin": hour_sin,
            "hour_of_day_cos": hour_cos,
            "day_of_week_sin": day_sin,
            "day_of_week_cos": day_cos,
            "is_weekend": is_weekend,
            "app_name_known": app_known,
            "is_ai_domain": is_ai,
            "port_443": is_443,
            "port_80": is_80,
            "method_get": is_get,
            "method_post": is_post,
            "ua_present": ua_present,
        })

    if len(features) < 2:
        return features

    # Compute session-level features across all events
    valid_ts = [t for t in timestamps if t > 0]
    if valid_ts:
        duration = max(valid_ts) - min(valid_ts)
        for f in features:
            f["session_duration_sec"] = round(duration, 2)

    # Request count per feature
    req_count = len(events)
    for f in features:
        f["request_count"] = float(req_count)

    # Burst detection: group requests by inter-arrival < 500ms
    if len(valid_ts) >= 2:
        sorted_ts = sorted(valid_ts)
        intervals = [abs(sorted_ts[i] - sorted_ts[i + 1]) * 1000 for i in range(len(sorted_ts) - 1)]
        avg_interval = sum(intervals) / len(intervals) if intervals else 0.0
        bursts: list[list[float]] = []
        current_burst: list[float] = [sorted_ts[0]]
        for i in range(1, len(sorted_ts)):
            if (sorted_ts[i] - sorted_ts[i - 1]) * 1000 < 500:
                current_burst.append(sorted_ts[i])
            else:
                if current_burst:
                    bursts.append(current_burst)
                current_burst = [sorted_ts[i]]
        if current_burst:
            bursts.append(current_burst)
        max_burst = max(len(b) for b in bursts) if bursts else 1

        for f in features:
            f["avg_inter_arrival_ms"] = round(avg_interval, 2)
            f["burst_count"] = float(len(bursts))
            f["max_burst_size"] = float(max_burst)

    return features


def _default_features() -> list[dict[str, float]]:
    import datetime
    now = datetime.datetime.now()
    return [{
        "request_bytes": 0.0,
        "response_bytes": 0.0,
        "total_bytes": 0.0,
        "session_duration_sec": 0.0,
        "request_count": 0.0,
        "burst_count": 0.0,
        "avg_inter_arrival_ms": 0.0,
        "max_burst_size": 0.0,
        "tls_version_score": 1.0,
        "sni_present": 0.0,
        "sni_entropy": 0.0,
        "tls_cipher_count": 0.0,
        "dns_query_count": 0.0,
        "dns_nxdomain_rate": 0.0,
        "dns_entropy": 0.0,
        "domain_entropy": 0.0,
        "hour_of_day_sin": math.sin(2 * math.pi * now.hour / 24),
        "hour_of_day_cos": math.cos(2 * math.pi * now.hour / 24),
        "day_of_week_sin": math.sin(2 * math.pi * now.weekday() / 7),
        "day_of_week_cos": math.cos(2 * math.pi * now.weekday() / 7),
        "is_weekend": 1.0 if now.weekday() >= 5 else 0.0,
        "app_name_known": 0.0,
        "is_ai_domain": 0.0,
        "port_443": 0.0,
        "port_80": 0.0,
        "method_get": 0.0,
        "method_post": 0.0,
        "ua_present": 0.0,
    }]
