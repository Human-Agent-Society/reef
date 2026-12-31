import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { basename, dirname, extname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { linesOf, obsoleteGuide } from "./check-input.mjs";
import GithubSlugger from "github-slugger";
import { marked, Parser } from "marked";
import { RstToHtmlCompiler } from "rst-compiler";

const docsRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const repoRoot = resolve(docsRoot, "..");
const excludedDirectories = new Set([
  ".agents",
  ".claude",
  ".git",
  ".mypy_cache",
  ".next",
  ".pytest_cache",
  ".reef",
  ".ruff_cache",
  ".venv",
  "node_modules",
  "out",
  "public",
  // Upstream submodule docs keep their own conventions and dead links;
  // reef links INTO third_party are still resolved as targets.
  "third_party",
]);

function filesWithExtension(directory, extension) {
  return readdirSync(directory).flatMap((name) => {
    if (excludedDirectories.has(name)) return [];
    const target = join(directory, name);
    if (statSync(target).isDirectory()) return filesWithExtension(target, extension);
    return extname(name) === extension ? [target] : [];
  });
}

// Headings are all this check needs, so code blocks compile to nothing.
function compileForHeadings(source) {
  const compiler = new RstToHtmlCompiler();
  compiler.useDirectiveGenerator({
    directives: ["code", "code-block"],
    generate(generatorState) {
      generatorState.writeLine("");
    },
  });
  return compiler.compile(linesOf(source)).body;
}

const headingCache = new Map();
function documentHeadings(file) {
  const cached = headingCache.get(file);
  if (cached) return cached;

  const headings = new Set();
  if (extname(file) === ".rst") {
    const html = compileForHeadings(readFileSync(file, "utf8"));
    for (const match of html.matchAll(/<h[1-6] id="([^"]+)">/g)) headings.add(match[1]);
    // An endpoint block keeps the anchor of its route, as lib/docs.ts endpointId gives it.
    for (const match of readFileSync(file, "utf8").matchAll(/^\.\. container:: endpoint\n\n   ``([A-Z]+ \/[^`\s]*)``$/gm)) {
      headings.add(match[1].toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, ""));
    }
  } else {
    // The ids that lib/docs.ts gives a README's headings, which are GitHub's.
    const slugger = new GithubSlugger();
    marked.walkTokens(markdownTokens(file), (token) => {
      if (token.type === "heading") headings.add(slugger.slug(plainHtml(Parser.parseInline(token.tokens))));
    });
  }
  headingCache.set(file, headings);
  return headings;
}

function plainHtml(value) {
  return value
    .replace(/<[^>]+>/g, " ")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&#39;", "'")
    .replaceAll("&amp;", "&")
    .replace(/\s+/g, " ")
    .trim();
}

const tokenCache = new Map();
function markdownTokens(file) {
  if (!tokenCache.has(file)) tokenCache.set(file, marked.lexer(readFileSync(file, "utf8")));
  return tokenCache.get(file);
}

// Every link and image of a Markdown file as marked reads it, so the check
// sees the links the site renders, reference links included, and not the text
// of code blocks; raw HTML contributes its href and src attributes.
function markdownLinks(file) {
  const links = [];
  marked.walkTokens(markdownTokens(file), (token) => {
    if (token.type === "link" || token.type === "image") links.push(token.href);
    if (token.type === "html") {
      for (const match of token.text.matchAll(/\s(?:href|src)="([^"]+)"/g)) links.push(match[1]);
    }
  });
  return links;
}

const failures = [];
function validateLink(file, href) {
  if (obsoleteGuide(href)) failures.push(`Obsolete SGLang guide in ${relative(repoRoot, file)}: ${href}`);
  if (/^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith("/")) return;

  const hashIndex = href.indexOf("#");
  const rawPath = hashIndex < 0 ? href : href.slice(0, hashIndex);
  const rawFragment = hashIndex < 0 ? "" : href.slice(hashIndex + 1);
  const pathname = decodeURIComponent(rawPath);
  const target = pathname ? resolve(dirname(file), pathname) : file;
  const display = `${relative(repoRoot, file)} -> ${href}`;

  if (!existsSync(target)) {
    failures.push(`missing target: ${display}`);
    return;
  }
  if (rawFragment && statSync(target).isFile() && [".md", ".rst"].includes(extname(target))) {
    const fragment = decodeURIComponent(rawFragment);
    if (!documentHeadings(target).has(fragment)) failures.push(`missing anchor: ${display}`);
  }
}

// GitHub renders RST with docutils and prints a directive it does not know as
// source text, so a page uses only docutils directives that the site renders.
// This runs first: the compiler below stops at a directive it does not know.
const githubDirectives = new Set(["code", "code-block", "container", "figure", "image", "list-table", "note", "tip", "warning"]);
const unknownDirectives = filesWithExtension(docsRoot, ".rst").flatMap((file) =>
  [...readFileSync(file, "utf8").matchAll(/^\s*\.\. ([a-z-]+)::/gm)]
    .filter((match) => !githubDirectives.has(match[1]))
    .map((match) => `${relative(repoRoot, file)} -> .. ${match[1]}::`),
);
if (unknownDirectives.length) {
  console.error(`Directives GitHub does not render:\n${unknownDirectives.join("\n")}`);
  process.exit(1);
}

const markdownFiles = filesWithExtension(repoRoot, ".md");
for (const file of markdownFiles) {
  for (const href of markdownLinks(file)) validateLink(file, href);
}

const rstFiles = filesWithExtension(docsRoot, ".rst");
for (const file of rstFiles) {
  const content = readFileSync(file, "utf8");
  for (const match of content.matchAll(/<([^<>\s]+)>`__?/g)) validateLink(file, match[1]);
  for (const match of content.matchAll(/^\.\. (?:image|figure)::\s+(\S+)/gm)) validateLink(file, match[1]);
  validateGridTables(file, content);
}

// A grid table line whose width differs from its border is silently dropped
// by the compiler, so the row vanishes from the site instead of failing the
// build. Every line of one table must be exactly as wide as its borders.
function validateGridTables(file, content) {
  const lines = content.split("\n");
  for (let i = 0; i < lines.length; i++) {
    if (!/^\s*\+[-=]/.test(lines[i])) continue;
    const start = i;
    const indent = lines[i].match(/^\s*/)[0];
    const width = lines[i].trimEnd().length;
    while (i < lines.length && /^\s*[+|]/.test(lines[i])) {
      const line = lines[i].trimEnd();
      if (line.length !== width || !line.startsWith(indent)) {
        failures.push(
          `misaligned grid table: ${relative(repoRoot, file)}:${i + 1} is ${line.length} chars, the table opened at line ${start + 1} with ${width}`,
        );
      }
      i++;
    }
  }
}

// The site's pages are the entries of navigationSources in lib/docs.ts, paths
// from docs/. A recipe README is user-guide/recipes/<directory>, as lib/docs.ts
// names it.
function docSlug(navigationPath) {
  if (navigationPath.endsWith(".rst")) return navigationPath.slice(0, -".rst".length);
  return `user-guide/recipes/${basename(dirname(navigationPath)).replaceAll("_", "-")}`;
}

const navigationPaths = [
  ...readFileSync(join(docsRoot, "site/lib/docs.ts"), "utf8").matchAll(/^\s*"([^"\s]+\.(?:rst|md))",?$/gm),
].map((match) => match[1]);
const siteSlugs = new Set();
for (const navigationPath of navigationPaths) {
  const slug = docSlug(navigationPath);
  if (siteSlugs.has(slug)) failures.push(`two pages at /docs/${slug}: one of them is ${navigationPath}`);
  siteSlugs.add(slug);
}

// Each recipe's README is its page, so every one must be in the navigation:
// every directory of recipes/ and recipes/beta/ that has a README.md.
const navigated = new Set(navigationPaths);
for (const directory of ["recipes", "recipes/beta"]) {
  for (const entry of readdirSync(join(repoRoot, directory), { withFileTypes: true })) {
    const readme = `../${directory}/${entry.name}/README.md`;
    if (entry.isDirectory() && existsSync(resolve(docsRoot, readme)) && !navigated.has(readme)) {
      failures.push(`recipe README missing from navigationSources in docs/site/lib/docs.ts: ${readme.slice(3)}`);
    }
  }
}

// A redirect leads to a page, never away from one, and has both slash forms.
const redirects = JSON.parse(readFileSync(join(docsRoot, "site/vercel.json"), "utf8")).redirects;
const redirectSources = new Set(redirects.map((redirect) => redirect.source));
const docsRoute = (path) => path.replace(/#.*$/, "").replace(/\/$/, "").replace(/^\/docs\/?/, "");
for (const { source, destination } of redirects) {
  if (!source.startsWith("/docs")) continue;
  if (siteSlugs.has(docsRoute(source))) failures.push(`redirect away from a page: ${source}`);
  if (destination.startsWith("/docs") && !siteSlugs.has(docsRoute(destination))) {
    failures.push(`redirect to a missing page: ${source} -> ${destination}`);
  }
  const otherForm = source.endsWith("/") ? source.slice(0, -1) : `${source}/`;
  if (!redirectSources.has(otherForm)) failures.push(`redirect without the form ${otherForm}: ${source}`);
}

// /docs is served by app/docs/page.tsx, which redirects into the reading order.
if (existsSync(join(docsRoot, "site/app/docs/page.tsx"))) siteSlugs.add("");
const siteSources = [
  ...filesWithExtension(join(docsRoot, "site/app"), ".tsx"),
  ...filesWithExtension(join(docsRoot, "site/components"), ".tsx"),
];
for (const file of siteSources) {
  const content = readFileSync(file, "utf8");
  for (const match of content.matchAll(/href=["'](\/docs(?:\/[^"'#?]*)?)["']/g)) {
    const route = match[1].replace(/\/$/, "");
    const slug = route === "/docs" ? "" : route.slice("/docs/".length);
    if (!siteSlugs.has(slug)) {
      failures.push(`missing site route: ${relative(repoRoot, file)} -> ${match[1]}`);
    }
  }
}

if (failures.length) {
  console.error(`Documentation link failures:\n${failures.join("\n")}`);
  process.exitCode = 1;
} else {
  console.log(`Validated ${markdownFiles.length} Markdown files, ${rstFiles.length} RST files, and internal docs routes.`);
}
