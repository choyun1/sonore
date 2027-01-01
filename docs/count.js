// Visitor counting for the sonore site, with GoatCounter (goatcounter.com).
//
// GoatCounter keeps only totals: pages viewed, referring sites, browser, operating
// system, screen width, country and language. It sets no cookies and does not store
// IP addresses (https://www.goatcounter.com/help/privacy). Cho chose it on
// 2027-01-01 over Cloudflare Web Analytics, which cannot count presses, and Umami
// Cloud, whose free tier caps the count.
//
// Besides page views this counts two kinds of press as events, so the totals show
// whether people listen and try code rather than only open pages: the first play of
// each sound on a page ("play" and the sound file's path), and buttons marked with a
// data-count attribute (the front page's Run, the live page's Start).
//
// Nothing loads on any address but the published site, so a page opened from the
// repository, the local preview or the tests sends nothing.
(() => {
  if (location.hostname !== "choyun1.github.io") return;
  const script = document.createElement("script");
  script.async = true;
  script.src = "https://gc.zgo.at/count.js";
  script.dataset.goatcounter = "https://choyun1.goatcounter.com/count";
  document.head.appendChild(script);

  const count = (path, title) => {
    if (window.goatcounter && window.goatcounter.count) window.goatcounter.count({ path, title, event: true });
  };
  const played = new Set();
  document.addEventListener("play", (event) => {
    const source = event.target.currentSrc || event.target.src;
    if (!source || played.has(source)) return;
    played.add(source);
    count(`play ${new URL(source).pathname}`, document.title);
  }, true);
  document.addEventListener("click", (event) => {
    const button = event.target.closest && event.target.closest("[data-count]");
    if (button) count(`${button.dataset.count} ${location.pathname}`, document.title);
  }, true);
})();
