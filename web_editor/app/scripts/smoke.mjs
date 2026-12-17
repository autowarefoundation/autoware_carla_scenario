// Smoke test of the built site in Chromium (Playwright): open the editor,
// wait for the sample map, open the preview (a run of the framework in
// Pyodide, shown in Rerun's viewer), and take screenshots.
//
//   npm run build && npm run smoke -- [out-dir]
//
// Uses the `playwright` package from the environment (not a dependency of
// this app); exits non-zero when a step fails.

import { createReadStream, existsSync, mkdirSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const here = dirname(fileURLToPath(import.meta.url));
const dist = join(here, "..", "dist");
const out = process.argv[2] ?? join(here, "..", "test-results");
mkdirSync(out, { recursive: true });

const TYPES = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".whl": "application/zip",
  ".zip": "application/zip",
  ".css": "text/css",
  ".wasm": "application/wasm",
  ".json": "application/json",
  ".gz": "application/gzip",
  ".svg": "image/svg+xml",
};

// Served under a sub-path, as GitHub Pages serves <site>/<version>/editor/.
const BASE = "/dev/editor/";
const server = createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://x");
  if (!url.pathname.startsWith(BASE)) {
    res.writeHead(404).end();
    return;
  }
  let path = normalize(join(dist, url.pathname.slice(BASE.length)));
  if (!path.startsWith(dist)) {
    res.writeHead(403).end();
    return;
  }
  if (existsSync(path) && statSync(path).isDirectory()) path = join(path, "index.html");
  if (!existsSync(path)) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { "content-type": TYPES[extname(path)] ?? "application/octet-stream" });
  createReadStream(path).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const browser = await chromium.launch();
const errors = [];
try {
  for (const theme of ["light", "dark"]) {
    const page = await browser.newPage({
      viewport: { width: 1600, height: 1000 },
      deviceScaleFactor: 1,
      colorScheme: theme,
    });
    page.on("pageerror", (e) => errors.push(`${theme}: ${e.message}`));
    page.on("console", (m) => {
      if (m.type() === "error") errors.push(`${theme} console: ${m.text()}`);
    });
    await page.goto(`http://127.0.0.1:${port}${BASE}`);
    await page.waitForSelector(".tl-grid", { timeout: 30000 });
    await page.waitForFunction(() => !document.querySelector(".map-status"), null, {
      timeout: 60000,
    });
    await page.waitForTimeout(500);
    await page.screenshot({ path: join(out, `editor-${theme}.png`) });
    if (theme === "dark") break;

    // Select the cut-in card, then the PASS condition.
    await page.click(".card:has-text('Cut in')");
    await page.waitForSelector(".cond");
    await page.screenshot({ path: join(out, "editor-action.png") });

    // Add an environment action, then undo it.
    const cards = await page.locator(".card").count();
    await page
      .locator(".tl-head", { hasText: "Environment" })
      .locator("select")
      .selectOption("traffic_signal");
    await page.waitForFunction((n) => document.querySelectorAll(".card").length === n + 1, cards);
    await page.keyboard.press("Escape");
    await page.click("button[title^='Undo']");
    await page.waitForFunction((n) => document.querySelectorAll(".card").length === n, cards);

    // Pick the ego's spawn lanelet on the map.
    await page.locator(".tl-head", { hasText: "Ego" }).first().click();
    await page.locator("button.pick").first().click();
    await page.waitForSelector(".pick-banner");
    const box = await page.locator(".map-panel canvas").boundingBox();
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
    const picked = await page
      .locator(".toast")
      .textContent({ timeout: 5000 })
      .catch(() => null);
    console.log(`pick: ${picked}`);
    if (!picked?.includes("Picked lanelet")) errors.push(`picking a lanelet failed: ${picked}`);
    await page.screenshot({ path: join(out, "editor-entity.png") });
    await page.click("button[title^='Undo']");

    // Download the YAML.
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.click("button:has-text('Download YAML')"),
    ]);
    const yamlPath = join(out, download.suggestedFilename());
    await download.saveAs(yamlPath);
    console.log(`downloaded ${yamlPath}`);

    await page.click(".card");
    await page.click("button:has-text('Validate')");
    await page.waitForSelector(".issues");
    await page.screenshot({ path: join(out, "editor-validate.png") });

    // The preview runs the framework in Pyodide: it needs the wheel bundle
    // in dist/wheels/ (PREVIEW_WHEELS when building the site).
    await page.click("button:has-text('Preview')");
    await page.waitForSelector(".preview-stage");
    const ran = await page
      .waitForSelector(".verdict-banner, .preview-message.error", { timeout: 600000 })
      .then(() => true)
      .catch(() => false);
    const failed = await page.locator(".preview-message.error").count();
    if (!ran || failed) {
      const message = await page
        .locator(".preview-message")
        .textContent()
        .catch(() => null);
      errors.push(`the preview did not run: ${message}`);
      await page.screenshot({ path: join(out, "preview-error.png") });
    } else {
      const verdict = await page.locator(".verdict-banner").textContent();
      console.log(`verdict: ${verdict}`);
      // Rerun's viewer draws into a canvas of its own.
      await page
        .waitForSelector(".rerun-view canvas", { timeout: 120000 })
        .catch(() => errors.push("Rerun's viewer did not start"));
      await page.waitForTimeout(3000);
      await page.screenshot({ path: join(out, "preview.png") });
    }
    await page.close();
  }
} finally {
  await browser.close();
  server.close();
}
console.log(`screenshots in ${out}`);
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
