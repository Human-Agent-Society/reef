import assert from "node:assert/strict";
import { test } from "node:test";
import { linesOf, obsoleteGuide, repositoryPath, siteRoutes } from "./check-input.mjs";
import { wordingFailures } from "./check-doc-contracts.mjs";

// Fixes: 3900eba13, 9c4b87623
test("checkout separators and newlines preserve matches and source locations in test fixtures", () => {
  const path = "tests/tasks/test_document.py";
  for (const separator of ["/", "\\"]) {
    for (const newline of ["\n", "\r\n"]) {
      const name = repositoryPath(path.replaceAll("/", separator));
      assert.equal(name, path);
      for (let prefix = 0; prefix < 15; prefix++) {
        const text = "# setup" + newline.repeat(prefix + 1);
        const original = text + 'environment["' + ["led", "ger"].join("") + '/__init__.py"] = ""';
        assert.equal(linesOf(text), "# setup" + "\n".repeat(prefix + 1));
        assert.ok(wordingFailures(name, original)[0].startsWith(path + ":" + (prefix + 2) + " "));
        assert.deepEqual(wordingFailures(name, text + 'environment["package/__init__.py"] = ""'), []);
      }
    }
  }
});

// Fixes: 57136e154
test("the obsolete SGLang install page is reported even with trailing slash, query or fragment", () => {
  for (const protocol of ["https", "http"]) {
    for (const suffix of ["", "/", "?platform=gpu", "#cuda", "/?source=docs#pip"]) {
      for (const host of ["docs.sglang.io", "example.org"]) {
        const base = `${protocol}://${host}/docs/`;
        assert.equal(obsoleteGuide(base + "get_started/install" + suffix), host === "docs.sglang.io");
        assert.equal(obsoleteGuide(base + "get-started/install" + suffix), false);
      }
    }
  }
});

test("site routes cover links in JSX, cards and news objects", () => {
  for (const delimiter of ["=", ": ", " :\n "]) {
    for (const quote of ["'", '"']) {
      for (const suffix of ["", "#top", "?key=value"]) {
        const source = "href" + delimiter + quote + "/docs/old/" + suffix + quote;
        assert.deepEqual(siteRoutes(source), ["/docs/old/"]);
      }
    }
  }
  assert.deepEqual(siteRoutes('href: "/docs-other"'), []);
});
