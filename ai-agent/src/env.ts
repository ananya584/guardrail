import { z } from "zod";

const envSchema = z.object({
  GUARDRAIL_API_URL: z.string().url(),
  /** Prefer management API key for unattended operation */
  GUARDRAIL_MANAGEMENT_API_KEY: z.string().min(16).optional(),
  GUARDRAIL_JWT: z.string().min(20).optional(),
  /** Comma-separated roots to scan (default: cwd) */
  GUARDRAIL_DISCOVERY_ROOTS: z.string().optional(),
  GUARDRAIL_AGENT_STATE_PATH: z.string().optional(),
  GUARDRAIL_AGENT_OUTPUT_DIR: z.string().optional(),
  GUARDRAIL_SCAN_INTERVAL_MS: z.coerce.number().min(30_000).default(300_000),
  VAULT_URL: z.string().url().optional(),
  VAULT_SERVICE_TOKEN: z.string().min(24).optional(),
  /** Write ingest keys to vault as quamin_ingest_{numericId} */
  GUARDRAIL_AGENT_VAULT_INGEST_KEYS: z.enum(["true", "false"]).default("false"),
  /** POST gateway provider/route when LLM keys detected (stores secrets in vault first) */
  GUARDRAIL_AGENT_GATEWAY_SYNC: z.enum(["true", "false"]).default("false"),
  /** Listen port for Prometheus metrics (0 = disabled) */
  GUARDRAIL_AGENT_METRICS_PORT: z.coerce.number().min(0).max(65535).default(9099),
  LOG_LEVEL: z.enum(["debug", "info", "warn", "error"]).default("info"),
});

export type AgentEnv = z.infer<typeof envSchema>;

export function loadEnv(): AgentEnv {
  const parsed = envSchema.safeParse(process.env);
  if (!parsed.success) {
    console.error("[ai-agent] invalid environment:", parsed.error.flatten().fieldErrors);
    throw new Error("invalid ai-agent environment");
  }
  const v = parsed.data;
  if (!v.GUARDRAIL_MANAGEMENT_API_KEY && !v.GUARDRAIL_JWT) {
    throw new Error("Set GUARDRAIL_MANAGEMENT_API_KEY or GUARDRAIL_JWT");
  }
  if (v.GUARDRAIL_AGENT_VAULT_INGEST_KEYS === "true") {
    if (!v.VAULT_URL || !v.VAULT_SERVICE_TOKEN) {
      throw new Error("Vault ingest keys enabled — set VAULT_URL and VAULT_SERVICE_TOKEN");
    }
  }
  if (v.GUARDRAIL_AGENT_GATEWAY_SYNC === "true") {
    if (!v.VAULT_URL || !v.VAULT_SERVICE_TOKEN) {
      throw new Error("Gateway sync requires VAULT_URL and VAULT_SERVICE_TOKEN");
    }
  }
  return v;
}

export function discoveryRoots(env: AgentEnv): string[] {
  const raw = env.GUARDRAIL_DISCOVERY_ROOTS?.trim();
  if (!raw) return [process.cwd()];
  return raw.split(",").map((s) => s.trim()).filter(Boolean);
}
