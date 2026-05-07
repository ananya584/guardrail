# Quamin AI Agent (Phase 2)

Autonomous discovery service that:

1. Scans **environment variables** and **package manifests** for OpenAI, Anthropic, LangChain, LlamaIndex, CrewAI, etc.
2. Registers a **`POST /api/target-systems`** row when a new fingerprint appears (deduped via agent state file + server-side `config.agentFingerprint`).
3. Optionally writes ingest keys to the **Rust vault** (`PUT /v1/secrets/{id}`).
4. Optionally **syncs gateway** providers/routes/virtual-keys when `GUARDRAIL_AGENT_GATEWAY_SYNC=true` (requires vault).

Deployment-model guidance for where this agent should run is in [docs/DEPLOYMENT_MODELS.md](../../docs/DEPLOYMENT_MODELS.md).

## Required environment

| Variable | Description |
|----------|-------------|
| `GUARDRAIL_API_URL` | Base URL of API (e.g. `https://guardrail.example.com`) |
| `GUARDRAIL_MANAGEMENT_API_KEY` **or** `GUARDRAIL_JWT` | Auth for API calls |

## Optional

| Variable | Default | Description |
|----------|---------|-------------|
| `GUARDRAIL_DISCOVERY_ROOTS` | `cwd` | Comma-separated paths for `package.json` / `requirements.txt` scan |
| `GUARDRAIL_AGENT_STATE_PATH` | `./.guardrail-ai-agent-state.json` | Dedupe registry |
| `GUARDRAIL_AGENT_OUTPUT_DIR` | — | Writes `target-{id}.env.example` snippets |
| `GUARDRAIL_SCAN_INTERVAL_MS` | `300000` | Rescan interval |
| `GUARDRAIL_AGENT_VAULT_INGEST_KEYS` | `false` | Store `vault:quamin_ingest_{id}` |
| `GUARDRAIL_AGENT_GATEWAY_SYNC` | `false` | Auto provider + default route + virtual key |
| `GUARDRAIL_AGENT_METRICS_PORT` | `9099` | Prometheus metrics on `/metrics` (`0` disables) |
| `VAULT_URL`, `VAULT_SERVICE_TOKEN` | — | Required when vault ingest or gateway sync is enabled |

## Run locally

```bash
cd services/ai-agent
pnpm install   # from repo root once
export GUARDRAIL_API_URL=http://127.0.0.1:8787
export GUARDRAIL_MANAGEMENT_API_KEY=…   # from POST /api/management/api-keys
pnpm dev
```

This package **does not** mutate customer application source trees; it emits optional `.env.example` snippets only.

## Production placement

Recommended defaults:

- **Quamin-hosted SaaS:** run the agent inside the customer environment with outbound HTTPS only to the Quamin API.
- **Customer-dedicated cloud:** run the agent in the same VPC / cluster as the customer Guardrail deployment.
- **On-prem / private cloud:** run the agent on a customer-controlled node or as a Kubernetes deployment; persist the state file if duplicate registration after restart is unacceptable.
