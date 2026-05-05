import { describe, expect, it } from "vitest";
import {
  discoverFromEnvironment,
  fingerprintForSignals,
  mergeDiscovery,
  scanPackageJson,
} from "./discovery.js";

describe("discovery", () => {
  it("detects OpenAI env", () => {
    const s = discoverFromEnvironment({ OPENAI_API_KEY: "sk-test" });
    expect(s.some((x) => x.id === "env:OPENAI_API_KEY")).toBe(true);
  });

  it("fingerprint is stable", () => {
    const a = discoverFromEnvironment({ OPENAI_API_KEY: "x" });
    const b = discoverFromEnvironment({ OPENAI_API_KEY: "y" });
    expect(fingerprintForSignals(a)).toBe(fingerprintForSignals(b));
  });

  it("mergeDiscovery dedupes", () => {
    const m = mergeDiscovery([process.cwd()], { OPENAI_API_KEY: "k", LANGCHAIN_TRACING_V2: "true" });
    expect(m.length).toBeGreaterThanOrEqual(2);
    const ids = new Set(m.map((x) => x.id));
    expect(ids.size).toBe(m.length);
  });

  it("scanPackageJson reads workspace package.json", () => {
    const s = scanPackageJson(process.cwd());
    expect(Array.isArray(s)).toBe(true);
  });
});
