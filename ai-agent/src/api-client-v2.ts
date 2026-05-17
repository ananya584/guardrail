import type { AgentEnv } from "./env.js";
import { log } from "./index.js";

const DEFAULT_TIMEOUT = 60_000;
const MAX_RETRIES = 3;
const BASE_DELAY_MS = 1000;
const MAX_DELAY_MS = 30_000;

function headers(env: AgentEnv): Record<string, string> {
  const h: Record<string, string> = {
    Accept: "application/json",
    "Content-Type": "application/json",
  };
  if (env.GUARDRAIL_MANAGEMENT_API_KEY) {
    h["Authorization"] = `Bearer ${env.GUARDRAIL_MANAGEMENT_API_KEY}`;
  } else if (env.GUARDRAIL_JWT) {
    h["Authorization"] = `Bearer ${env.GUARDRAIL_JWT}`;
  }
  return h;
}

function apiBase(env: AgentEnv): string {
  return env.GUARDRAIL_API_URL.replace(/\/+$/, "");
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isRetryableStatus(status: number): boolean {
  return status === 429 || status === 502 || status === 503 || status === 504;
}

async function fetchWithRetry(
  url: string,
  init: RequestInit,
  maxRetries = MAX_RETRIES,
): Promise<Response> {
  let lastError: Error | null = null;

  for (let attempt = 0; attempt < maxRetries; attempt++) {
    try {
      const response = await fetch(url, init);
      if (response.ok || !isRetryableStatus(response.status)) {
        return response;
      }
      lastError = new Error(`HTTP ${response.status}`);
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err));
    }

    if (attempt < maxRetries - 1) {
      const delay = Math.min(BASE_DELAY_MS * Math.pow(2, attempt), MAX_DELAY_MS);
      const jitter = Math.random() * 0.3 * delay;
      await sleep(delay + jitter);
      log("warn", "retry_attempt", { url, attempt: attempt + 1, maxRetries, delayMs: Math.round(delay) });
    }
  }

  throw lastError ?? new Error("max retries exceeded");
}

interface CacheEntry<T> {
  data: T;
  expiresAt: number;
}

class ApiCache {
  private cache = new Map<string, CacheEntry<unknown>>();
  private readonly ttlMs: number;

  constructor(ttlMs = 300_000) { // 5 minutes default
    this.ttlMs = ttlMs;
  }

  get<T>(key: string): T | null {
    const entry = this.cache.get(key);
    if (!entry) return null;
    if (Date.now() > entry.expiresAt) {
      this.cache.delete(key);
      return null;
    }
    return entry.data as T;
  }

  set<T>(key: string, data: T): void {
    this.cache.set(key, {
      data,
      expiresAt: Date.now() + this.ttlMs,
    });
  }

  invalidate(pattern?: string): void {
    if (!pattern) {
      this.cache.clear();
      return;
    }
    for (const key of this.cache.keys()) {
      if (key.includes(pattern)) this.cache.delete(key);
    }
  }

  size(): number {
    return this.cache.size;
  }
}

const cache = new ApiCache();

export function getCacheStats(): { size: number } {
  return { size: cache.size() };
}

export async function apiGet<T>(env: AgentEnv, path: string): Promise<T> {
  const url = `${apiBase(env)}${path.startsWith("/") ? path : `/${path}`}`;
  const cacheKey = `GET:${url}`;

  const cached = cache.get<T>(cacheKey);
  if (cached) {
    log("debug", "cache_hit", { url, cacheKey });
    return cached;
  }

  log("debug", "cache_miss", { url });
  const res = await fetchWithRetry(url, {
    headers: headers(env),
    signal: AbortSignal.timeout(DEFAULT_TIMEOUT),
  });

  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`GET ${path} → ${res.status} ${text.slice(0, 200)}`);
  }

  const data = await res.json() as T;
  cache.set(cacheKey, data);
  return data;
}

export async function apiPost<T>(env: AgentEnv, path: string, body: unknown): Promise<T> {
  const url = `${apiBase(env)}${path.startsWith("/") ? path : `/${path}`}`;
  const res = await fetchWithRetry(url, {
    method: "POST",
    headers: headers(env),
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(120_000),
  });

  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`POST ${path} → ${res.status} ${text.slice(0, 200)}`);
  }

  // Invalidate relevant caches on mutations
  if (path.includes("/target-systems") || path.includes("/gateway")) {
    cache.invalidate("/api/target-systems");
    cache.invalidate("/api/gateway");
  }

  return res.json() as Promise<T>;
}

export type TargetSystemRow = {
  id: string;
  name: string;
  type?: string;
  tags?: string[];
  config?: Record<string, unknown>;
};

export async function listTargetSystems(env: AgentEnv): Promise<TargetSystemRow[]> {
  return apiGet<TargetSystemRow[]>(env, "/api/target-systems");
}

export type CreatedTarget = TargetSystemRow & { ingestKey?: string };

export async function createTargetSystem(
  env: AgentEnv,
  body: Record<string, unknown>,
): Promise<CreatedTarget> {
  return apiPost<CreatedTarget>(env, "/api/target-systems", body);
}

export type ProviderRow = { id: string; slug: string; name: string; models?: string[] };

export async function listProviders(env: AgentEnv): Promise<ProviderRow[]> {
  return apiGet<ProviderRow[]>(env, "/api/gateway/providers");
}

export async function createProvider(env: AgentEnv, body: Record<string, unknown>): Promise<ProviderRow> {
  return apiPost<ProviderRow>(env, "/api/gateway/providers", body);
}

export async function createVirtualKey(env: AgentEnv, body: Record<string, unknown>): Promise<{ id: string }> {
  return apiPost<{ id: string }>(env, "/api/gateway/virtual-keys", body);
}

export async function createRoute(env: AgentEnv, body: Record<string, unknown>): Promise<{ id: string }> {
  return apiPost<{ id: string }>(env, "/api/gateway/routes", body);
}

export async function listGuardrails(env: AgentEnv): Promise<{ id: string }[]> {
  return apiGet<{ id: string }[]>(env, "/api/guardrails");
}

export async function listRoutes(env: AgentEnv): Promise<{ id: string; name: string }[]> {
  return apiGet<{ id: string; name: string }[]>(env, "/api/gateway/routes");
}