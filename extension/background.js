importScripts("config.js", "api.js");

chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});

// Content scripts can't call the backend themselves (their requests carry the shop's origin), so they ask us.
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type !== "ANALYZE") return;
  shopsafeAnalyze(msg.payload).then(
    (data) => sendResponse({ ok: true, data }),
    (err) => sendResponse({ ok: false, error: err.message }),
  );
  return true; // keep the channel open for the async answer
});
