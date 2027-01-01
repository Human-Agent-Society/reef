// Exercise the static export with local assets and no external requests.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { resolve, sep } from "node:path";
import { after, before, test } from "node:test";
import { chromium } from "playwright-core";
import { inlineCodeHtml } from "../lib/code-html.ts";

const root = resolve("out");
const origin = "https://site.test";
let browser;
let page;
before(async () => {
  browser = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  page = await browser.newPage({ hasTouch: true });
  page.setDefaultTimeout(30000);
  await page.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    const file = resolve(root, "." + decodeURIComponent(url.pathname), url.pathname.endsWith("/") ? "index.html" : "");
    if (url.origin !== origin || !file.startsWith(root + sep) || !existsSync(file)) return route.abort();
    return route.fulfill({ path: file });
  });
  await page.goto(origin + "/docs/getting-started/quickstart/");
  await page.waitForSelector(".code-copy");
  await page.evaluate(() => document.fonts.ready);
});
after(async () => browser?.close());

// Fixes: 818997d76, f9b7545ca
test("all three font families load from the exact local packages in the lockfile", async () => {
  const lock = JSON.parse(readFileSync("package-lock.json", "utf8"));
  const deps = JSON.parse(readFileSync("package.json", "utf8")).dependencies;
  const fonts = Object.keys(deps).filter(name => name.startsWith("@fontsource"));
  assert.equal(fonts.length, 3);
  for (const name of fonts) assert.equal(deps[name], lock.packages["node_modules/" + name].version);
  for (const family of ["dm-sans", "dm-mono", "source-serif"]) {
    const loaded = await page.evaluate(async (name) => {
      const value = getComputedStyle(document.documentElement).getPropertyValue("--font-" + name);
      return (await document.fonts.load("16px " + value.split(",")[0])).length;
    }, family);
    assert.ok(loaded > 0, family);
  }
});

// Fixes: cd79b4513, d52e88fd8
test("logo, tabs and sidebar text align above and below the maximum page width", async () => {
  for (const width of [901, 1024, 1280, 1281, 1439, 1440, 1441, 1737, 2560]) {
    await page.setViewportSize({ width, height: 820 });
    const offsets = await page.evaluate(() =>
      [".logo", ".header-tabs a", ".sidebar-group-title", ".sidebar-group a"].map(selector => {
        const element = document.querySelector(selector);
        return element.getBoundingClientRect().left + parseFloat(getComputedStyle(element).paddingLeft);
      }));
    for (const x of offsets) assert.ok(Math.abs(x - (32 + Math.max(0, (width - 1440) / 2))) <= 1, width + ": " + offsets);
  }
});

// Fixes: adf267568, c1d1eef6c, 70638d783
test("small screens keep navigation, copy controls and two-column labels usable", async () => {
  for (const width of [320, 359, 360, 375, 412, 600, 601, 640, 641, 768, 900]) {
    await page.setViewportSize({ width, height: 800 });
    await page.evaluate((width) => {
      const check = (value, reason) => { if (!value) throw new Error(width + ": " + reason); };
      const visible = (selector) => document.querySelector(selector).getBoundingClientRect().width > 0;
      check(visible(".menu-toggle") && !visible(".docs-sidebar"), "mobile navigation");
      check(document.documentElement.scrollWidth <= width, "page overflow");
      check(visible(".header-tabs") === (width > 640), "tabs");
      for (const button of document.querySelectorAll(".code-copy")) {
        const b = button.getBoundingClientRect();
        const header = button.closest(".code-head").getBoundingClientRect();
        check(Math.abs(b.top + b.bottom - header.top - header.bottom) <= 2, "copy button");
        check(b.left >= 0 && b.right <= width, "copy outside viewport");
      }
      if (width <= 600) {
        const table = document.createElement("table");
        document.querySelector(".markdown-body").append(table);
        for (const columns of [2, 3]) {
          table.innerHTML = "<tr><td>Loss family</td>" + "<td>content</td>".repeat(columns - 1) + "</tr>";
          check((getComputedStyle(table.querySelector("td")).whiteSpace === "nowrap") === (columns === 2), "label");
        }
        table.remove();
      }
    }, width);
  }
});

// Fixes: 0a9586b91
test("diagram text round-trips without literal line feeds through HTML parsing", async () => {
  for (let count = 1; count <= 16; count++) {
    const code = "graph TD\n" + "  A-->B\n\n".repeat(count) + '  B["<edge> & &#10;"]';
    const html = inlineCodeHtml(code);
    assert.ok(!html.includes("\n"));
    assert.equal(await page.evaluate(value => {
      const block = document.createElement("pre");
      block.innerHTML = value;
      return block.textContent;
    }, html), code);
  }
});

// Fixes: 9c77304c0
test("anchors clear the header and mixed search terms preserve matches and keyboard focus", async () => {
  for (const width of [375, 768, 1440]) {
    await page.setViewportSize({ width, height: 780 });
    const heading = page.locator("main h2[id]").first();
    await heading.evaluate(element => element.scrollIntoView());
    assert.ok((await heading.boundingBox()).y >= (await page.locator(".site-header").boundingBox()).height);
    await page.locator(".search-trigger").click();
    const field = page.getByRole("searchbox").or(page.getByLabel("Search query"));
    await field.fill("Reef unmatchedzzz");
    await page.waitForSelector(".search-results a");
    await page.keyboard.press("Shift+Tab");
    assert.equal(await page.evaluate(() => document.activeElement.closest('[role="dialog"]') !== null), true);
    await page.keyboard.press("Escape");
    await page.waitForFunction(() => document.activeElement.matches(".search-trigger"));
  }
});

// Fixes: 7267c4ff7, 09c99639e
test("theme keys cycle through dark first and navigation restores the stored value", async () => {
  await page.setViewportSize({ width: 1440, height: 820 });
  await page.emulateMedia({ colorScheme: "light" });
  for (const mode of ["dark", "light", "auto"]) {
    await page.locator('.theme-switch button[aria-checked="true"]').press("ArrowRight");
    await page.waitForSelector(`.theme-switch button[data-mode="${mode}"][aria-checked="true"]`);
    await page.evaluate(() => { document.documentElement.dataset.theme = "stale"; });
    const previous = page.url();
    await page.locator(".docs-sidebar a:not([aria-current])").first().click();
    await page.waitForURL(url => url.href !== previous);
    await page.waitForFunction(theme => document.documentElement.dataset.theme === theme, mode === "dark" ? "dark" : "light");
  }
});
