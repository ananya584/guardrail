import type { AgentEnv } from "./env.js";
import {
  createProvider,
  createRoute,
  createVirtualKey,
  listGuardrails,
  listProviders,
  apiGet,
  type ProviderRow,
} from "./api-client.js";
import { vaultPutPlaintext } from "./vault.js";
import * as metrics from "./metrics.js";

type RouteRow = { id: string; name: string };

async function listRoutes(env: AgentEnv): Promise<RouteRow[]> {
  return apiGet<RouteRow[]>(env, "/api/gateway/routes");
}

/** Store discovered provider API keys from process.env into vault and ensure gateway rows exist. */
export async function syncGatewayFromEnvironment(env: AgentEnv): Promise<void> {
  if (env.GUARDRAIL_AGENT_GATEWAY_SYNC !== "true") return;
  const vaultUrl = env.VAULT_URL!;
  const token = env.VAULT_SERVICE_TOKEN!;

  let providers = await listProviders(env);
  const bySlug = () => new Map(providers.map((p) => [p.slug, p]));

  async function ensureOpenAI(): Promise<ProviderRow | null> {
    const existing = bySlug().get("openai");
    if (existing) return existing;
    const key = process.env.OPENAI_API_KEY?.trim();
    if (!key) return null;
    const secretId = "quamin_agent_discovered_openai";
    const put = await vaultPutPlaintext(vaultUrl, token, secretId, key);
    if (!put.ok) throw new Error(put.error);
    metrics.bumpVaultWrite();
    const created = await createProvider(env, {
      name: "Auto-discovered OpenAI",
      slug: "openai",
      apiKey: `vault:${secretId}`,
      models: ["gpt-4o-mini", "gpt-4o"],
      status: "active",
    });
    metrics.bumpGatewayOp();
    providers = await listProviders(env);
    return created;
  }

  async function ensureAnthropic(): Promise<ProviderRow | null> {
    const existing = bySlug().get("anthropic");
    if (existing) return existing;
    const key = process.env.ANTHROPIC_API_KEY?.trim();
    if (!key) return null;
    const secretId = "quamin_agent_discovered_anthropic";
    const put = await vaultPutPlaintext(vaultUrl, token, secretId, key);
    if (!put.ok) throw new Error(put.error);
    metrics.bumpVaultWrite();
    const created = await createProvider(env, {
      name: "Auto-discovered Anthropic",
      slug: "anthropic",
      apiKey: `vault:${secretId}`,
      models: ["claude-3-5-sonnet-20241022"],
      status: "active",
    });
    metrics.bumpGatewayOp();
    providers = await listProviders(env);
    return created;
  }

  const openai = await ensureOpenAI();
  const anthropic = await ensureAnthropic();
  const primary: ProviderRow | null = openai ?? anthropic ?? null;
  if (!primary) return;

  const routes = await listRoutes(env);
  if (routes.length > 0) return;

  const gr = await listGuardrails(env);
  const guardrailIds = gr.map((g) => g.id).slice(0, 12);

  const model =
    primary.slug === "anthropic"
      ? "claude-3-5-sonnet-20241022"
      : "gpt-4o-mini";

  await createRoute(env, {
    name: "Auto default route",
    strategy: "single",
    targets: [{ providerId: primary.id, model }],
    guardrailIds: guardrailIds.length > 0 ? guardrailIds : undefined,
    status: "active",
  });
  metrics.bumpGatewayOp();

  await createVirtualKey(env, {
    name: "ai-agent-default",
    providerId: primary.id,
    rateLimit: 120,
  });
  metrics.bumpGatewayOp();
}
