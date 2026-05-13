import { createHash } from "node:crypto";
import { readFileSync, existsSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";

export type TargetSystemType =
  | "openai-agent"
  | "anthropic-agent"
  | "langchain"
  | "autogen"
  | "crewai"
  | "llamaindex"
  | "custom-api"
  | "rag-pipeline"
  | "chatbot"
  | "code-assistant"
  | "other"
  | "cohere-agent"
  | "mistral-agent"
  | "huggingface-agent"
  | "gemini-agent"
  | "azure-openai-agent"
  | "bedrock-agent"
  | "ollama-agent"
  | "vllm-agent"
  | "semantic-kernel"
  | "promptlayer"
  | "helicone"
  | "langsmith"
  | "guardrails-ai";

export type DiscoveredSignal = {
  id: string;
  kind: "env" | "package" | "file" | "code" | "log";
  evidence: string;
  suggestedType: TargetSystemType;
  risk: "low" | "medium" | "high";
  confidence: number; // 0.0 - 1.0
  root?: string;
  metadata?: Record<string, unknown>;
};

const PKG_HINTS: Array<{
  match: RegExp;
  type: TargetSystemType;
  risk: DiscoveredSignal["risk"];
  confidence: number;
}> = [
  // OpenAI ecosystem
  { match: /^openai$/i, type: "openai-agent", risk: "medium", confidence: 0.9 },
  { match: /^@langchain\/openai$/i, type: "langchain", risk: "medium", confidence: 0.85 },
  { match: /^@azure\/openai$/i, type: "azure-openai-agent", risk: "medium", confidence: 0.9 },

  // Anthropic
  { match: /^@anthropic-ai\/sdk$/i, type: "anthropic-agent", risk: "medium", confidence: 0.9 },
  { match: /^anthropic$/i, type: "anthropic-agent", risk: "medium", confidence: 0.85 },

  // LangChain ecosystem
  { match: /^langchain$/i, type: "langchain", risk: "medium", confidence: 0.9 },
  { match: /^@langchain\//i, type: "langchain", risk: "medium", confidence: 0.85 },

  // LlamaIndex
  { match: /^llamaindex$/i, type: "llamaindex", risk: "medium", confidence: 0.9 },
  { match: /^@llamaindex\//i, type: "llamaindex", risk: "medium", confidence: 0.85 },

  // Other agents
  { match: /^autogen-agentchat$/i, type: "autogen", risk: "medium", confidence: 0.9 },
  { match: /^crewai$/i, type: "crewai", risk: "medium", confidence: 0.9 },
  { match: /^semantic-kernel$/i, type: "semantic-kernel", risk: "low", confidence: 0.85 },

  // Cohere, Mistral, Hugging Face
  { match: /^cohere-ai$/i, type: "cohere-agent", risk: "medium", confidence: 0.85 },
  { match: /^@mistralai\/mistralai$/i, type: "mistral-agent", risk: "medium", confidence: 0.85 },
  { match: /^@huggingface\/inference$/i, type: "huggingface-agent", risk: "medium", confidence: 0.85 },

  // Infrastructure
  { match: /^ollama$/i, type: "ollama-agent", risk: "low", confidence: 0.8 },
  { match: /^vllm$/i, type: "vllm-agent", risk: "low", confidence: 0.8 },

  // Observability
  { match: /^langsmith$/i, type: "langsmith", risk: "low", confidence: 0.7 },
  { match: /^helicone$/i, type: "helicone", risk: "low", confidence: 0.7 },
  { match: /^promptlayer$/i, type: "promptlayer", risk: "low", confidence: 0.7 },

  // Guardrails
  { match: /^guardrails-ai$/i, type: "guardrails-ai", risk: "low", confidence: 0.8 },
];

// Enhanced code patterns for detecting LLM usage in source code
const CODE_PATTERNS: { pattern: RegExp; type: TargetSystemType; confidence: number }[] = [
  { pattern: /new\s+OpenAI\s*\(/i, type: "openai-agent", confidence: 0.9 },
  { pattern: /ChatOpenAI\s*[({]/i, type: "langchain", confidence: 0.85 },
  { pattern: /Anthropic\s*[({]/i, type: "anthropic-agent", confidence: 0.9 },
  { pattern: /ChatAnthropic\s*[({]/i, type: "langchain", confidence: 0.85 },
  { pattern: /from\s+langchain/i, type: "langchain", confidence: 0.8 },
  { pattern: /llama_index/i, type: "llamaindex", confidence: 0.8 },
  { pattern: /RAG\s+chain/i, type: "rag-pipeline", confidence: 0.9 },
  { pattern: /VectorStore/i, type: "rag-pipeline", confidence: 0.8 },
  { pattern: /embeddings?\s*[({]/i, type: "rag-pipeline", confidence: 0.75 },
];

export function discoverFromEnvironment(env: NodeJS.ProcessEnv = process.env): DiscoveredSignal[] {
  const out: DiscoveredSignal[] = [];

  // OpenAI
  if (env.OPENAI_API_KEY?.trim()) {
    out.push({
      id: "env:OPENAI_API_KEY",
      kind: "env",
      evidence: "OPENAI_API_KEY is set — OpenAI client likely present",
      suggestedType: "openai-agent",
      risk: "medium",
      confidence: 0.95,
    });
  }

  // Anthropic
  if (env.ANTHROPIC_API_KEY?.trim()) {
    out.push({
      id: "env:ANTHROPIC_API_KEY",
      kind: "env",
      evidence: "ANTHROPIC_API_KEY is set",
      suggestedType: "anthropic-agent",
      risk: "medium",
      confidence: 0.95,
    });
  }

  // Google/Gemini
  if (env.GOOGLE_GENERATIVE_AI_API_KEY?.trim() || env.GEMINI_API_KEY?.trim()) {
    out.push({
      id: "env:GOOGLE_GEMINI",
      kind: "env",
      evidence: "Google/Gemini LLM env key detected",
      suggestedType: "gemini-agent",
      risk: "low",
      confidence: 0.9,
    });
  }

  // Azure OpenAI
  if (env.AZURE_OPENAI_API_KEY?.trim() || env.AZURE_OPENAI_ENDPOINT?.trim()) {
    out.push({
      id: "env:AZURE_OPENAI",
      kind: "env",
      evidence: "Azure OpenAI credentials detected",
      suggestedType: "azure-openai-agent",
      risk: "medium",
      confidence: 0.9,
    });
  }

  // AWS Bedrock
  if (env.AWS_ACCESS_KEY_ID?.trim() && env.AWS_SECRET_ACCESS_KEY?.trim()) {
    out.push({
      id: "env:AWS_BEDROCK",
      kind: "env",
      evidence: "AWS credentials detected (possible Bedrock usage)",
      suggestedType: "bedrock-agent",
      risk: "medium",
      confidence: 0.7,
    });
  }

  // Cohere
  if (env.COHERE_API_KEY?.trim()) {
    out.push({
      id: "env:COHERE_API_KEY",
      kind: "env",
      evidence: "Cohere API key detected",
      suggestedType: "cohere-agent",
      risk: "medium",
      confidence: 0.9,
    });
  }

  // Mistral
  if (env.MISTRAL_API_KEY?.trim()) {
    out.push({
      id: "env:MISTRAL_API_KEY",
      kind: "env",
      evidence: "Mistral API key detected",
      suggestedType: "mistral-agent",
      risk: "medium",
      confidence: 0.9,
    });
  }

  // Ollama
  if (env.OLLAMA_BASE_URL?.trim() || env.OLLAMA_HOST?.trim()) {
    out.push({
      id: "env:OLLAMA",
      kind: "env",
      evidence: "Ollama local LLM detected",
      suggestedType: "ollama-agent",
      risk: "low",
      confidence: 0.85,
    });
  }

  // LangChain tracing
  if (env.LANGCHAIN_API_KEY?.trim() || env.LANGCHAIN_TRACING_V2 === "true") {
    out.push({
      id: "env:LANGCHAIN",
      kind: "env",
      evidence: "LangChain tracing / API env detected",
      suggestedType: "langchain",
      risk: "medium",
      confidence: 0.85,
    });
  }

  // LlamaIndex
  if (env.LLAMA_INDEX_API_KEY?.trim()) {
    out.push({
      id: "env:LLAMA_INDEX",
      kind: "env",
      evidence: "LlamaIndex API env detected",
      suggestedType: "llamaindex",
      risk: "medium",
      confidence: 0.85,
    });
  }

  return out;
}

export function scanPackageJson(root: string): DiscoveredSignal[] {
  const pkgPath = join(root, "package.json");
  if (!existsSync(pkgPath)) return [];

  let pkg: { dependencies?: Record<string, string>; devDependencies?: Record<string, string> };
  try {
    pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as typeof pkg;
  } catch {
    return [];
  }

  const deps = { ...pkg.dependencies, ...pkg.devDependencies };
  const out: DiscoveredSignal[] = [];

  for (const name of Object.keys(deps)) {
    for (const hint of PKG_HINTS) {
      if (hint.match.test(name)) {
        out.push({
          id: `pkg:${root}:${name}`,
          kind: "package",
          evidence: `Dependency "${name}" in ${pkgPath}`,
          suggestedType: hint.type,
          risk: hint.risk,
          confidence: hint.confidence,
          root,
        });
        break;
      }
    }
  }

  return dedupeSignals(out);
}

// Scan Python requirements.txt
export function scanPythonHints(root: string): DiscoveredSignal[] {
  const req = join(root, "requirements.txt");
  const out: DiscoveredSignal[] = [];

  if (existsSync(req)) {
    const txt = readFileSync(req, "utf8").toLowerCase();
    if (txt.includes("langchain")) {
      out.push({
        id: `py:${root}:langchain`,
        kind: "file",
        evidence: `requirements.txt mentions langchain (${req})`,
        suggestedType: "langchain",
        risk: "medium",
        confidence: 0.8,
        root,
      });
    }
    if (txt.includes("openai")) {
      out.push({
        id: `py:${root}:openai`,
        kind: "file",
        evidence: `requirements.txt mentions openai (${req})`,
        suggestedType: "openai-agent",
        risk: "medium",
        confidence: 0.8,
        root,
      });
    }
    if (txt.includes("llama-index") || txt.includes("llamaindex")) {
      out.push({
        id: `py:${root}:llamaindex`,
        kind: "file",
        evidence: `requirements.txt mentions llama-index (${req})`,
        suggestedType: "llamaindex",
        risk: "medium",
        confidence: 0.8,
        root,
      });
    }
    if (txt.includes("anthropic")) {
      out.push({
        id: `py:${root}:anthropic`,
        kind: "file",
        evidence: `requirements.txt mentions anthropic (${req})`,
        suggestedType: "anthropic-agent",
        risk: "medium",
        confidence: 0.8,
        root,
      });
    }
  }

  return dedupeSignals(out);
}

// Scan source code for LLM usage patterns
export function scanSourceCode(root: string, maxFiles = 50): DiscoveredSignal[] {
  const out: DiscoveredSignal[] = [];

  try {
    const files = readdirSync(root)
      .filter((f) => /\.(ts|js|py)$/i.test(f))
      .slice(0, maxFiles);

    for (const file of files) {
      const filePath = join(root, file);
      try {
        const stats = statSync(filePath);
        if (stats.size > 500_000) continue; // Skip large files

        const content = readFileSync(filePath, "utf8");

        for (const { pattern, type, confidence } of CODE_PATTERNS) {
          if (pattern.test(content)) {
            out.push({
              id: `code:${root}:${file}`,
              kind: "code",
              evidence: `File ${file} contains LLM usage pattern`,
              suggestedType: type,
              risk: "medium",
              confidence,
              root,
              metadata: { file, pattern: pattern.source },
            });
          }
        }
      } catch {
        // Skip files we can't read
      }
    }
  } catch {
    // Skip if we can't read directory
  }

  return dedupeSignals(out);
}

// Scan log files for AI-related patterns
export function scanLogFiles(root: string): DiscoveredSignal[] {
  const out: DiscoveredSignal[] = [];

  try {
    const files = readdirSync(root)
      .filter((f) => /\.(log|txt)$/i.test(f))
      .slice(0, 20);

    for (const file of files) {
      const filePath = join(root, file);
      try {
        const stats = statSync(filePath);
        if (stats.size > 1_000_000) continue; // Skip large files

        const content = readFileSync(filePath, "utf8");
        const lower = content.toLowerCase();

        const aiKeywords = ["openai", "anthropic", "langchain", "llm", "gpt", "claude"];
        const matchedKeywords = aiKeywords.filter((kw) => lower.includes(kw));

        if (matchedKeywords.length >= 2) {
          out.push({
            id: `log:${root}:${file}`,
            kind: "log",
            evidence: `Log file ${file} mentions: ${matchedKeywords.join(", ")}`,
            suggestedType: "custom-api",
            risk: "low",
            confidence: 0.6,
            root,
            metadata: { file, keywords: matchedKeywords },
          });
        }
      } catch {
        // Skip files we can't read
      }
    }
  } catch {
    // Skip if we can't read directory
  }

  return dedupeSignals(out);
}

function dedupeSignals(signals: DiscoveredSignal[]): DiscoveredSignal[] {
  const seen = new Set<string>();
  return signals.filter((s) => {
    if (seen.has(s.id)) return false;
    seen.add(s.id);
    return true;
  });
}

export function mergeDiscovery(roots: string[], env: NodeJS.ProcessEnv): DiscoveredSignal[] {
  const all = [...discoverFromEnvironment(env)];
  for (const r of roots) {
    all.push(...scanPackageJson(r));
    all.push(...scanPythonHints(r));
    all.push(...scanSourceCode(r));
    all.push(...scanLogFiles(r));
  }
  return dedupeSignals(all);
}

export function fingerprintForSignals(signals: DiscoveredSignal[]): string {
  const hasher = createHash("sha256");
  const sortedIds = signals.map((s) => s.id).sort();
  hasher.update(sortedIds.join("|"));
  // Add confidence scores to fingerprint for more precise detection
  for (const s of signals) {
    hasher.update(String(s.confidence));
  }
  return hasher.digest("hex");
}

// Calculate aggregate confidence score for registration decision
export function calculateAggregateConfidence(signals: DiscoveredSignal[]): number {
  if (signals.length === 0) return 0;

  const sorted = [...signals].sort((a, b) => b.confidence - a.confidence);
  const topThree = sorted.slice(0, 3);

  const sum = topThree.reduce((acc, s) => acc + s.confidence, 0);
  return Math.min(1.0, sum / topThree.length + signals.length * 0.05);
}

// Smart registration decision
export function shouldRegister(
  signals: DiscoveredSignal[],
  existingFingerprints: Set<string>,
  minConfidence = 0.6,
): { should: boolean; reason: string; confidence: number } {
  if (signals.length === 0) {
    return { should: false, reason: "no signals", confidence: 0 };
  }

  const fp = fingerprintForSignals(signals);
  if (existingFingerprints.has(fp)) {
    return { should: false, reason: "already registered", confidence: 0 };
  }

  const confidence = calculateAggregateConfidence(signals);
  if (confidence < minConfidence) {
    return { should: false, reason: `confidence too low: ${confidence.toFixed(2)}`, confidence };
  }

  const highRiskCount = signals.filter((s) => s.risk === "high").length;
  if (highRiskCount > signals.length / 2) {
    return { should: true, reason: "high-risk signals detected", confidence };
  }

  return { should: true, reason: "confidence threshold met", confidence };
}