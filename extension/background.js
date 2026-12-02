if (typeof importScripts === "function") importScripts("config.js", "api.js");

if (typeof chrome !== "undefined") {
  chrome.sidePanel?.setPanelBehavior?.({ openPanelOnActionClick: true })?.catch?.(() => {});
}

// Content scripts can't call the backend themselves (their requests carry the shop's origin), so they ask us.
function handleBackgroundMessage(msg, _sender, sendResponse, analyzeFn) {
  if (msg?.type !== "ANALYZE") return false;
  const run = analyzeFn || (typeof shopsafeAnalyze === "function" ? shopsafeAnalyze : null);
  Promise.resolve()
    .then(() => {
      if (!run) throw new Error("shopsafeAnalyze unavailable");
      return run(msg.payload);
    })
    .then(
      (data) => sendResponse({ ok: true, data }),
      (err) => sendResponse({ ok: false, error: err?.message || String(err || "Unknown error") }),
    );
  return true; // keep the channel open for the async answer
}

if (typeof chrome !== "undefined" && chrome.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => handleBackgroundMessage(msg, sender, sendResponse));
}

if (typeof module !== "undefined") module.exports = { handleBackgroundMessage };
