// jsdom render check for evals/site/index.html (DATA-LAYOUT.md section 4: zero console errors before publishing).
// Loads the page's pinned CDN scripts from local copies of the SAME versions, in the page's order, serves
// data/ through a stubbed fetch, then clicks every tab-like button and reports console errors and page text.
// Usage: node render.js <index.html> <data dir> [needle ...]   (needles: strings the rendered page must contain)
// Exit code 1 on any console error or missing needle. NOCLICK=1 checks the initial view only (a click
// sequence can end on a view that hides a needle). The dependencies (package.json) are resolved from
// RENDER_NODE_MODULES, else ./node_modules: `npm ci` there once, outside $HOME.
const fs = require("fs");
const path = require("path");

const [html, dataDir, ...needles] = process.argv.slice(2);
const modules = process.env.RENDER_NODE_MODULES || path.join(__dirname, "node_modules");
const { JSDOM, VirtualConsole } = require(path.join(modules, "jsdom"));
const local = {
  "react.production.min.js": "react/umd/react.production.min.js",
  "react-dom.production.min.js": "react-dom/umd/react-dom.production.min.js",
  "prop-types.min.js": "prop-types/prop-types.min.js",
  "Recharts.min.js": "recharts/umd/Recharts.js",
};
let page = fs.readFileSync(html, "utf8");
const order = [];
page = page.replace(/<script([^>]*)src="https:\/\/cdnjs[^"]*\/([^"/]+)"([^>]*)><\/script>/g, (m, a, file) => {
  if (!local[file]) throw new Error(`no local copy for ${file}`);
  order.push(file);
  return `<script>${fs.readFileSync(path.join(modules, local[file]), "utf8").replace(/<\/script>/g, "<\\/script>")}</script>`;
});

const errors = [];
const vc = new VirtualConsole();
vc.on("error", (...a) => errors.push(a.map(String).join(" ").slice(0, 300)));
vc.on("jsdomError", (e) => errors.push("jsdomError: " + String(e.message || e).slice(0, 300)));

const dom = new JSDOM(page, {
  runScripts: "dangerously",
  pretendToBeVisual: true,
  url: "https://artifact.local/",
  virtualConsole: vc,
  beforeParse(win) {
    win.fetch = async (url) => {
      const rel = String(url).replace(/^https:\/\/artifact\.local\//, "").replace(/^\.?\//, "").replace(/^data\//, "");
      const f = path.join(dataDir, rel);
      if (!fs.existsSync(f)) return { ok: false, status: 404, json: async () => { throw new Error("404 " + rel); }, text: async () => "" };
      const body = fs.readFileSync(f, "utf8");
      return { ok: true, status: 200, json: async () => JSON.parse(body), text: async () => body };
    };
    win.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
    win.matchMedia = () => ({ matches: false, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {} });
    win.HTMLElement.prototype.scrollIntoView = () => {};
    win.scrollTo = () => {}; // jsdom: "Not implemented: window.scrollTo" is not a page error
  },
});

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  await wait(4000);
  const doc = dom.window.document;
  console.log("script order:", order.join(" -> "), "| Recharts global:", typeof dom.window.Recharts);
  const sel = doc.querySelector("#sel-model");
  if (sel) console.log("run picker options:", [...sel.querySelectorAll("option")].map((o) => o.value).join(" | "),
                      "| groups:", [...sel.querySelectorAll("optgroup")].map((g) => g.label).join(" | "));
  const clicked = new Set();
  for (let pass = 0; pass < (process.env.NOCLICK ? 0 : 2); pass++) {
    for (const b of [...doc.querySelectorAll("button, [role=tab]")]) {
      const t = (b.textContent || "").trim().slice(0, 40);
      if (!t || clicked.has(t)) continue;
      clicked.add(t);
      b.dispatchEvent(new dom.window.MouseEvent("click", { bubbles: true }));
      await wait(300);
    }
  }
  await wait(1500);
  const text = doc.body.textContent || "";
  console.log(`clicked ${clicked.size} buttons; body text ${text.length} chars`);
  let missing = 0;
  for (const n of needles) {
    const found = text.includes(n);
    missing += found ? 0 : 1;
    console.log(`needle ${JSON.stringify(n)}: ${found ? "FOUND" : "MISSING"}`);
  }
  console.log(`${errors.length} console errors`);
  errors.slice(0, 10).forEach((e) => console.log("  ERR", e));
  process.exit(errors.length || missing ? 1 : 0);
})();
