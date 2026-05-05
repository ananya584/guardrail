/**
 * Minimal Rust vault HTTP client (PUT/GET) — mirrors api-server expectations.
 */

export type VaultPutResult = { ok: true } | { ok: false; error: string };

export async function vaultPutPlaintext(
  vaultUrl: string,
  token: string,
  secretId: string,
  plaintext: string,
  timeoutMs = 15_000,
): Promise<VaultPutResult> {
  const base = vaultUrl.replace(/\/+$/, "");
  const url = `${base}/v1/secrets/${encodeURIComponent(secretId)}`;
  try {
    const res = await fetch(url, {
      method: "PUT",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ plaintext }),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) {
      const t = await res.text().catch(() => "");
      return { ok: false, error: `vault PUT ${res.status} ${t.slice(0, 200)}` };
    }
    return { ok: true };
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
}
