// Shared by the background worker and the side panel (both run with the extension's origin, which the backend's CORS allows).
async function shopsafeAnalyze(payload, { timeoutMs = 30000 } = {}) {
  const base = String((typeof self !== "undefined" ? self.SHOPSAFE_API : globalThis.SHOPSAFE_API) || "").replace(/\/+$/, "");
  if (!base) throw new Error("Thiếu địa chỉ backend trong config.js.");

  const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
  const timer = ctrl && timeoutMs > 0 ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
  try {
    const res = await fetch(base + "/api/analyze-page", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: ctrl?.signal,
    });
    let parsedOk = true;
    const data = await res.json().catch(() => { parsedOk = false; return null; });
    if (!res.ok) throw new Error(data?.error?.message || `HTTP ${res.status}`);
    if (!parsedOk || !data || typeof data !== "object") {
      throw new Error("Máy chủ trả về dữ liệu không hợp lệ (không phải JSON).");
    }
    return data;
  } catch (e) {
    if (e?.name === "AbortError") {
      throw new Error("Quá thời gian chờ phản hồi từ máy chủ AI. Vui lòng thử lại.");
    }
    throw e;
  } finally {
    if (timer) clearTimeout(timer);
  }
}

if (typeof module !== "undefined") module.exports = { shopsafeAnalyze };
