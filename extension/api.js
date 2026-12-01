// Shared by the background worker and the side panel (both run with the extension's origin, which the backend's CORS allows).
async function shopsafeAnalyze(payload) {
  const base = String(self.SHOPSAFE_API || "").replace(/\/+$/, "");
  const res = await fetch(base + "/api/analyze-page", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data?.error?.message || `HTTP ${res.status}`);
  return data;
}
