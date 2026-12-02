// ?api=<url> points the page at another backend, for local testing only: on the real site a link must never be able
// to make ShopSafe show answers from someone else's server.
window.SHOPSAFE_API =
  (/^(localhost|127\.0\.0\.1)$/.test(location.hostname) && new URLSearchParams(location.search).get("api")) ||
  "https://shopsafe-api.duckdns.org";
