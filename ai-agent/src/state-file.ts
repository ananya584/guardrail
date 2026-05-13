import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { dirname } from "node:path";
import { mkdirSync } from "node:fs";

export type AgentState = {
  version: 1;
  fingerprints: string[];
  registrations: Record<
    string,
    {
      targetId: string;
      name: string;
      vaultSecretId?: string;
      createdAt: string;
      confidence?: number;
    }
  >;
};

const emptyState = (): AgentState => ({
  version: 1,
  fingerprints: [],
  registrations: {},
});

export function loadState(path: string): AgentState {
  if (!existsSync(path)) return emptyState();
  try {
    const raw = readFileSync(path, "utf8");
    const j = JSON.parse(raw) as AgentState;
    if (j.version !== 1 || typeof j.registrations !== "object") return emptyState();
    return {
      version: 1,
      fingerprints: Array.isArray(j.fingerprints) ? j.fingerprints : [],
      registrations: j.registrations ?? {},
    };
  } catch {
    return emptyState();
  }
}

export function saveState(path: string, state: AgentState): void {
  const dir = dirname(path);
  mkdirSync(dir, { recursive: true });
  writeFileSync(path, JSON.stringify(state, null, 2), "utf8");
}
