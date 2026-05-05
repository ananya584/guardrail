let cycles = 0;
let registrations = 0;
let errors = 0;
let vaultWrites = 0;
let gatewayOps = 0;

export function bumpCycle(): void {
  cycles += 1;
}
export function bumpRegistration(): void {
  registrations += 1;
}
export function bumpError(): void {
  errors += 1;
}
export function bumpVaultWrite(): void {
  vaultWrites += 1;
}
export function bumpGatewayOp(): void {
  gatewayOps += 1;
}

export function prometheusText(): string {
  return [
    "# HELP quamin_ai_agent_rescan_cycles_total Discovery/rescan loop iterations.",
    "# TYPE quamin_ai_agent_rescan_cycles_total counter",
    `quamin_ai_agent_rescan_cycles_total ${cycles}`,
    "# HELP quamin_ai_agent_target_registrations_total Successful POST /api/target-systems from agent.",
    "# TYPE quamin_ai_agent_target_registrations_total counter",
    `quamin_ai_agent_target_registrations_total ${registrations}`,
    "# HELP quamin_ai_agent_errors_total Agent-side failures (API, vault, IO).",
    "# TYPE quamin_ai_agent_errors_total counter",
    `quamin_ai_agent_errors_total ${errors}`,
    "# HELP quamin_ai_agent_vault_writes_total Ingest keys written to Rust vault.",
    "# TYPE quamin_ai_agent_vault_writes_total counter",
    `quamin_ai_agent_vault_writes_total ${vaultWrites}`,
    "# HELP quamin_ai_agent_gateway_mutations_total Gateway provider/route/key mutations.",
    "# TYPE quamin_ai_agent_gateway_mutations_total counter",
    `quamin_ai_agent_gateway_mutations_total ${gatewayOps}`,
    "",
  ].join("\n");
}
