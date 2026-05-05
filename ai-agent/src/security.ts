// Security utilities for Guardrail AI Agent

const PRIVATE_IP_PATTERNS = [
  /^127\./, /^10\./, /^172\.(1[6-9]|2\d|3[01])\./, /^192\.168\./,
  /^169\.254\./, /^0\./, /^::1$/, /^fc00:/i, /^fe80:/i,
];

const BLOCKED_HOSTS = [
  "localhost", "localhost.localdomain", "metadata.google.internal",
  "169.254.169.254", "metadata.aws.internal",
];

export function isPrivateIP(ip: string): boolean {
  return PRIVATE_IP_PATTERNS.some((p) => p.test(ip));
}

export function isBlockedHost(host: string): boolean {
  const h = host.toLowerCase();
  return BLOCKED_HOSTS.some((b) => h === b || h.endsWith(`.${b}`));
}

export function validateURL(urlString: string): { valid: boolean; error?: string } {
  try {
    const url = new URL(urlString);
    const hostname = url.hostname.toLowerCase();
    
    if (isBlockedHost(hostname)) {
      return { valid: false, error: `Blocked host: ${hostname}` };
    }
    
    if (hostname.match(/^(\d{1,3}\.){3}\d{1,3}$/)) {
      if (isPrivateIP(hostname)) {
        return { valid: false, error: `Private IP: ${hostname}` };
      }
    }
    
    return { valid: true };
  } catch {
    return { valid: false, error: "Invalid URL" };
  }
}

// Rate limiter using in-memory Map
const requestCounts = new Map<string, { count: number; resetTime: number }>();
let lastCleanup = Date.now();

function cleanupRateLimiter(): void {
  const now = Date.now();
  if (now - lastCleanup < 60_000) return;
  lastCleanup = now;
  for (const [key, entry] of requestCounts) {
    if (now > entry.resetTime) requestCounts.delete(key);
  }
}

export function checkRateLimit(key: string, limit: number, windowMs: number): boolean {
  cleanupRateLimiter();
  const now = Date.now();
  const entry = requestCounts.get(key);
  
  if (!entry || now > entry.resetTime) {
    requestCounts.set(key, { count: 1, resetTime: now + windowMs });
    return true;
  }
  
  if (entry.count >= limit) {
    return false;
  }

  entry.count++;
  return true;
}