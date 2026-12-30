import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { basename, dirname, join, posix } from "node:path";
import { fileURLToPath } from "node:url";
import langJson from "@shikijs/langs/json";
import langPython from "@shikijs/langs/python";
import langShellscript from "@shikijs/langs/shellscript";
import langShellsession from "@shikijs/langs/shellsession";
import langYaml from "@shikijs/langs/yaml";
import GithubSlugger from "github-slugger";
import { Marked } from "marked";
import {
  RstDefinitionList,
  RstDefinitionListItem,
  type RstDirective,
  type RstDirectiveGenerator,
  RstFieldList,
  RstFieldListItem,
  type RstGeneratorState,
  type RstNode,
  type RstNodeGenerator,
  RstParagraph,
  RstStrongEmphasis,
  RstToHtmlCompiler,
} from "rst-compiler";
import { createHighlighterCoreSync } from "shiki/core";
import { createJavaScriptRegexEngine } from "shiki/engine/javascript";
import { siteConfig } from "./site";

export type TocItem = {
  id: string;
  title: string;
  level: 2 | 3;
};

export type Doc = {
  slug: string;
  title: string;
  description: string;
  content: string;
  // The page's path in the repository: docs/<section>/<page>.rst or recipes/[beta/]<recipe>/README.md.
  sourcePath: string;
  toc: TocItem[];
};

export type NavItem = {
  title: string;
  description: string;
  href: string;
  slug: string;
};

export type NavGroup = {
  title: string;
  items: NavItem[];
};

const docsRoot = join(dirname(fileURLToPath(import.meta.url)), "../..");
const repoRoot = join(docsRoot, "..");

const navigationSources: ReadonlyArray<{ title: string; files: ReadonlyArray<string> }> = [
  {
    title: "Getting Started",
    files: [
      "getting-started/intro.rst",
      "getting-started/quickstart.rst",
      "getting-started/concepts.rst",
      "getting-started/installation.rst",
      "reference/glossary.rst",
    ],
  },
  {
    // Recipes: the definition of a recipe first, then how to write one, then the recipes and algorithms that exist.
    title: "Recipes",
    files: [
      "user-guide/recipes/recipe-directory.rst",
      "user-guide/recipes/recipe-protocol.rst",
      "user-guide/recipes/recipe-manifest.rst",
      "user-guide/recipes/recipe-scripts.rst",
      "user-guide/recipes/recipe-data.rst",
      "developer-guide/write-a-recipe.rst",
      "reference/recipe-script-api.rst",
      "user-guide/recipes.rst",
      // Recipes with control of their own
      "../recipes/tttd/README.md",
      "../recipes/openclawrl/README.md",
      "../recipes/meta_harness/README.md",
      "../recipes/ace/README.md",
      "../recipes/reasoning_bank/README.md",
      "../recipes/skill_library/README.md",
      // The examples of the built-in algorithms: weight training, then harness evolution
      "../recipes/sao/README.md",
      "../recipes/sdft/README.md",
      "../recipes/sdpo/README.md",
      "../recipes/opd/README.md",
      "../recipes/gepa/README.md",
      // The templates for a new recipe and a new example
      "../recipes/minimal/README.md",
      "../recipes/basic/README.md",
      // Beta: weight training, harness evolution, then the recipes that generate tasks
      "../recipes/beta/coral/README.md",
      "../recipes/beta/reefine/README.md",
      "../recipes/beta/autoenvscaling/README.md",
      "../recipes/beta/continual_envs/README.md",
      "../recipes/beta/spade/README.md",
    ],
  },
  {
    title: "Guides",
    files: [
      "user-guide/use-reef.rst",
      "user-guide/connect-an-agent.rst",
      "user-guide/evolve-your-model.rst",
      "user-guide/evolve-your-harness.rst",
    ],
  },
  {
    title: "Python API",
    files: [
      "reference/python-protocols.rst",
      "developer-guide/write-an-algorithm.rst",
    ],
  },
  {
    title: "Deployment",
    files: [
      "user-guide/production.rst",
      "user-guide/operate.rst",
      "concepts/state-model.rst",
      "developer-guide/production-interfaces.rst",
      "reference/cli.rst",
      "reference/configuration.rst",
      "reference/configuration-inference.rst",
      "reference/configuration-training.rst",
      "reference/configuration-harness.rst",
      "reference/configuration-routing.rst",
      "reference/configuration-observability.rst",
      "reference/configuration-settings.rst",
    ],
  },
  {
    title: "HTTP API",
    files: [
      "reference/http-api.rst",
      "reference/http-api-inference.rst",
      "reference/http-api-records.rst",
      "reference/http-api-scenarios.rst",
      "reference/http-api-artifacts.rst",
      "reference/http-api-training.rst",
      "reference/http-api-evaluation.rst",
      "reference/http-api-harness.rst",
      "reference/http-api-data-items.rst",
      "reference/http-api-data-upload.rst",
      "reference/http-api-recipe-runs.rst",
      "reference/http-api-status.rst",
    ],
  },
  {
    title: "Contributing",
    files: [
      "contributing/codebase-structure.rst",
      "reference/services.rst",
      "reference/plugins.rst",
      "contributing/development.rst",
    ],
  },
  {
    title: "Internal Data Service API",
    files: [
      "reference/data-service-rest/overview.rst",
      "reference/data-service-rest/runtime-training.rst",
    ],
  },
];

// The site loads only the files listed above, so a page missing from the list
// does not merely go unlinked — it 404s. Adding a page under a section
// directory now fails the build until it is placed in the reading order.
const navigated = new Set<string>(navigationSources.flatMap((group) => group.files));
// Pages live in one directory per navigation section, so a page's path names
// its section and the URL follows the path.
const sectionDirectories = ["getting-started", "user-guide", "user-guide/recipes", "developer-guide", "reference", "reference/data-service-rest", "concepts", "contributing"];
const navigableSources = [
  ...readdirSync(docsRoot),
  ...sectionDirectories.flatMap((directory) =>
    readdirSync(join(docsRoot, directory)).map((name) => `${directory}/${name}`),
  ),
].filter((name) => name.endsWith(".rst"));
// scripts/check-doc-links.mjs checks that every recipe README is listed too.
const unnavigated = navigableSources.filter((name) => !navigated.has(name));
if (unnavigated.length > 0) {
  throw new Error(
    `Documentation pages missing from navigationSources, so they would 404: ${unnavigated.join(", ")}`,
  );
}

// Every page carries its path as its slug, so each one has a route of its own
// and none of them claims /docs. That route redirects to docsIndexHref below.
// A recipe's README is the page user-guide/recipes/<directory>, with hyphens
// for underscores; a beta recipe's too.
function slugFromNavigationPath(navigationPath: string) {
  if (navigationPath.endsWith(".rst")) return navigationPath.slice(0, -".rst".length);
  return `user-guide/recipes/${basename(dirname(navigationPath)).replaceAll("_", "-")}`;
}

function decodeHtml(value: string) {
  return value
    .replaceAll("&amp;", "&")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&apos;", "'")
    .replace(/&#(\d+);/g, (_, value: string) => String.fromCodePoint(Number(value)))
    .replace(/&#x([0-9a-f]+);/gi, (_, value: string) => String.fromCodePoint(Number.parseInt(value, 16)));
}

function plainHtml(value: string) {
  return decodeHtml(value.replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
}

function escapeHtml(value: string) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

// Every token color is a var(--syntax-*) reference, so the highlighted HTML is
// theme-neutral: the light and dark values live in globals.css and the site's
// data-theme toggle switches them with no second render. The unscoped entry
// sets the block's background and text to the same variables the plain pre
// styling uses, keeping shiki's inline styles in step with the chrome.
const syntaxTheme = {
  name: "reef",
  settings: [
    { settings: { foreground: "var(--code-text)", background: "var(--code)" } },
    { scope: "comment", settings: { foreground: "var(--syntax-comment)", fontStyle: "italic" } },
    { scope: "string", settings: { foreground: "var(--syntax-string)" } },
    { scope: "string.regexp", settings: { foreground: "var(--syntax-regexp)" } },
    // Keywords and declarations: Python def/class are storage.type, not keyword.
    { scope: ["keyword", "storage", "constant.language"], settings: { foreground: "var(--syntax-keyword)" } },
    // Plain operators (=, +, |) stay in the base ink; word operators read as keywords.
    { scope: "keyword.operator", settings: { foreground: "var(--code-text)" } },
    {
      scope: ["keyword.operator.word", "keyword.operator.logical", "keyword.operator.expression"],
      settings: { foreground: "var(--syntax-keyword)" },
    },
    {
      scope: [
        "entity.name.function",
        "entity.name.class",
        "entity.name.type",
        "entity.name.namespace",
        "meta.function-call.generic",
      ],
      settings: { foreground: "var(--syntax-title)" },
    },
    // Mapping keys: entity.name.tag covers YAML, support.type.property-name JSON.
    // Values keep the string color, so keys and values stay distinct.
    { scope: ["entity.name.tag", "support.type.property-name"], settings: { foreground: "var(--syntax-title)" } },
    { scope: "constant.numeric", settings: { foreground: "var(--syntax-number)" } },
    { scope: ["support.function", "support.class", "support.type"], settings: { foreground: "var(--syntax-built-in)" } },
    { scope: ["variable", "variable.parameter"], settings: { foreground: "var(--syntax-variable)" } },
  ],
};

// The directive generator below runs synchronously, so this uses the sync core
// with the JavaScript regex engine: no WASM to await, and the whole corpus
// highlights in well under a second at build time. The grammars loaded here
// are exactly the languages the docs use; "text" and "mermaid" are absent on
// purpose so those blocks fall through to the escaped-pre path, which keeps
// ASCII diagrams verbatim and preserves the language-mermaid class contract
// that markdown.tsx uses to mount diagrams.
const highlighter = createHighlighterCoreSync({
  themes: [syntaxTheme],
  langs: [langPython, langShellscript, langYaml, langShellsession, langJson],
  engine: createJavaScriptRegexEngine(),
});

function highlightedHtml(code: string, language: string) {
  if (!highlighter.getLoadedLanguages().includes(language)) return undefined;
  const html = highlighter.codeToHtml(code, {
    lang: language,
    theme: "reef",
    transformers: [
      {
        pre(node) {
          // Keep the classes the unhighlighted path emits so styling and any
          // downstream selector on language-X apply to both kinds of block.
          node.properties.class = `${String(node.properties.class ?? "")} code language-${language}`.trim();
        },
      },
    ],
  });
  // One line of HTML: the RST generator re-indents every literal newline it
  // writes, and inside <pre> that indent becomes phantom leading spaces on
  // nested code blocks. As the entity, the newline survives untouched and
  // parses back into real text, so rendering, copying, and consumers that
  // read textContent (the mermaid path) all see the original line breaks.
  return html.replace(/\n/g, "&#10;");
}

// Connector glyphs are fixed-size inline SVG, never authored characters: they
// do not scale with any viewBox, so the ASCII-only source rule and the
// body-size label rule both hold. CSS rotates them when a figure stacks.
function arrowSvg(kind: "next" | "loop") {
  const path =
    kind === "next"
      ? '<path d="M5 12h13"/><path d="m13 7 5 5-5 5"/>'
      : '<polyline points="9 10 4 15 9 20"/><path d="M20 4v7a4 4 0 0 1-4 4H4"/>';
  return (
    `<svg class="fig-arrow fig-arrow-${kind}" width="18" height="18" viewBox="0 0 24 24"` +
    ' fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"' +
    ` stroke-linejoin="round" aria-hidden="true">${path}</svg>`
  );
}

// The items of the definition lists in a container, and its fields; an Error
// naming the page for any other child, which the site would not show.
function containerParts(node: RstDirective, sourcePath: string) {
  const items: RstDefinitionListItem[] = [];
  const fields: RstFieldListItem[] = [];
  for (const child of node.children) {
    if (child instanceof RstDefinitionList) {
      items.push(...child.children.filter((item) => item instanceof RstDefinitionListItem));
    } else if (child instanceof RstFieldList) {
      fields.push(...child.children.filter((item) => item instanceof RstFieldListItem));
    } else {
      throw new Error(`${sourcePath}: a ${node.initContentText} container holds a definition list, not ${child.nodeType}`);
    }
  }
  return { items, fields };
}

// `.. container:: flow` is the lifecycle figure: a definition list with one
// stage per item (a bold term for the emphasis tint), and an optional `:Loop:`
// field for the labeled return arrow. GitHub shows the list as it is. Stages
// are DOM text in flex cards, so labels hold their size and the strip reflows
// to a vertical stack on narrow screens.
function writeFlow(generatorState: RstGeneratorState, node: RstDirective, sourcePath: string) {
  const { items, fields } = containerParts(node, sourcePath);
  const loop = fields.find((field) => field.nameText === "Loop");
  if (fields.length !== (loop ? 1 : 0)) throw new Error(`${sourcePath}: a flow takes no field but :Loop:`);
  generatorState.writeLine('<figure class="fig fig-flow"><div class="fig-flow-track">');
  items.forEach((item, index) => {
    if (index > 0) generatorState.writeLine(arrowSvg("next"));
    const [first] = item.term;
    const emphasized = item.term.length === 1 && first instanceof RstStrongEmphasis;
    generatorState.writeLine(`<div class="fig-flow-stage${emphasized ? " fig-emphasis" : ""}">`);
    generatorState.writeLine('<span class="fig-flow-title">');
    // A bold term keeps its text in the node itself, not in children.
    if (emphasized) generatorState.writeLine(escapeHtml(first.textContent));
    else generatorState.writeLineVisitor(() => generatorState.visitNodes(item.term));
    generatorState.writeLine('</span><span class="fig-flow-caption">');
    visitInline(generatorState, item.definition);
    generatorState.writeLine("</span></div>");
  });
  generatorState.writeLine("</div>");
  if (loop) {
    generatorState.writeLine(`<div class="fig-flow-loop">${arrowSvg("loop")}<span>`);
    visitInline(generatorState, loop.body);
    generatorState.writeLine("</span></div>");
  }
  generatorState.writeLine("</figure>");
}

// `.. container:: config` is reference rows: a definition list whose term is
// the key as a literal, with the default as an optional classifier
// (``key`` : default). Each key gets an id, so rows are deep-linkable without
// spending headings on them.
// The row ids already written on each page. A key that repeats on one page, such as ``limit`` on two endpoints,
// gets -2, -3 and so on, so that no two rows share an id and the first row keeps the plain one.
const configIds = new WeakMap<RstGeneratorState, Map<string, number>>();

function writeConfig(generatorState: RstGeneratorState, node: RstDirective, sourcePath: string) {
  const { items, fields } = containerParts(node, sourcePath);
  if (fields.length) throw new Error(`${sourcePath}: a config container takes no field`);
  const used = configIds.get(generatorState) ?? new Map<string, number>();
  configIds.set(generatorState, used);
  generatorState.writeLine('<div class="config-card">');
  for (const item of items) {
    const key = item.term.map((text) => text.textContent).join("");
    const base = `cfg-${key.toLowerCase().replace(/[^a-z0-9_.-]+/g, "-")}`;
    const count = (used.get(base) ?? 0) + 1;
    used.set(base, count);
    const id = count === 1 ? base : `${base}-${count}`;
    generatorState.writeLine(
      `<div class="config-row" id="${escapeHtml(id)}"><code class="config-key">${escapeHtml(key)}</code>`,
    );
    generatorState.writeLine('<span class="config-desc">');
    for (const classifier of item.classifiers) {
      generatorState.writeLine('<span class="config-default">');
      generatorState.writeLineVisitor(() => generatorState.visitNodes(classifier));
      generatorState.writeLine("</span>");
    }
    visitInline(generatorState, item.definition);
    generatorState.writeLine("</span></div>");
  }
  generatorState.writeLine("</div>");
}

// The HTML of a code directive: highlighted when the language loads, else escaped.
function codeHtml(node: RstDirective) {
  const language = /^[a-z0-9_+#.-]+$/i.test(node.initContentText) ? node.initContentText.toLowerCase() : "text";
  const fallback = escapeHtml(node.rawBodyText).replace(/\n/g, "&#10;");
  return (
    highlightedHtml(node.rawBodyText, language) ?? `<pre class="code language-${escapeHtml(language)}">${fallback}</pre>`
  );
}

// The anchor of an endpoint, as its old ``METHOD /path`` heading had it, so links such as
// http-api-records.rst#post-reef-report keep working when the section's title changes.
export function endpointId(endpoint: string) {
  return endpoint.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
}

// `.. container:: endpoint` opens each endpoint section under its title: the route as one literal paragraph,
// ``POST /reef/train``, then an optional **Served by:** paragraph. It renders as one bar: the method, the path with
// its parameters set apart, and the services that answer it.
function writeEndpoint(generatorState: RstGeneratorState, node: RstDirective, sourcePath: string) {
  const [route, served, ...rest] = node.children;
  const match = route instanceof RstParagraph ? route.textContent.trim().match(/^(GET|POST|PUT|DELETE) (\/\S*)$/) : null;
  if (!match || rest.length || (served && !(served instanceof RstParagraph))) {
    throw new Error(`${sourcePath}: an endpoint container holds \`\`METHOD /path\`\` and an optional **Served by:**`);
  }
  const [, method, path] = match;
  const pathHtml = escapeHtml(path).replace(/\{[^}]+\}/g, (param) => `<span class="endpoint-param">${param}</span>`);
  generatorState.writeLine(
    `<div class="endpoint" id="${endpointId(`${method} ${path}`)}">` +
      `<span class="endpoint-method endpoint-${method.toLowerCase()}">${method}</span>` +
      `<code class="endpoint-path">${pathHtml}</code>`,
  );
  if (served) {
    const [label, ...body] = served.children;
    if (!(label instanceof RstStrongEmphasis) || label.textContent.trim() !== "Served by:") {
      throw new Error(`${sourcePath}: the second paragraph of an endpoint container is **Served by:**`);
    }
    generatorState.writeLine('<span class="endpoint-served">Served by');
    generatorState.writeLineVisitor(() => generatorState.visitNodes(body));
    generatorState.writeLine("</span>");
  }
  generatorState.writeLine("</div>");
}

// `.. container:: errors` is a definition list of status codes, ``400`` or ``502, 504``, and when each is returned.
function writeErrors(generatorState: RstGeneratorState, node: RstDirective, sourcePath: string) {
  const { items, fields } = containerParts(node, sourcePath);
  if (fields.length) throw new Error(`${sourcePath}: an errors container takes no field`);
  generatorState.writeLine('<div class="api-errors">');
  for (const item of items) {
    const statuses = item.term.map((text) => text.textContent).join("").split(/,\s*|\s+or\s+/);
    if (!statuses.every((status) => /^\d{3}$/.test(status))) {
      throw new Error(`${sourcePath}: an errors term is status codes, not ${statuses.join(", ")}`);
    }
    generatorState.writeLine('<div class="api-error"><span class="api-statuses">');
    for (const status of statuses) {
      generatorState.writeLine(`<span class="api-status api-status-${status[0]}xx">${status}</span>`);
    }
    generatorState.writeLine('</span><span class="api-error-desc">');
    visitInline(generatorState, item.definition);
    generatorState.writeLine("</span></div>");
  }
  generatorState.writeLine("</div>");
}

// `.. container:: example` holds a request's code block and then its response's: one card, each block labeled.
function writeExample(generatorState: RstGeneratorState, node: RstDirective, sourcePath: string) {
  const blocks = node.children;
  if (!blocks.length || !blocks.every((block) => (block as RstDirective).directive === "code")) {
    throw new Error(`${sourcePath}: an example container holds code blocks only`);
  }
  generatorState.writeLine('<div class="api-example">');
  blocks.forEach((block, index) => {
    const label = index === 0 ? "Request" : "Response";
    generatorState.writeLine(codeHtml(block as RstDirective).replace(/^<pre /, `<pre data-label="${label}" `));
  });
  generatorState.writeLine("</div>");
}

// The page brief is a plain RST field list whose fields are these labels, so
// GitHub renders it as a table: who the page is for, what to have ready, and
// what the reader has at the end. Any other field list renders as usual.
const PAGE_BRIEF_FIELDS = new Set(["For", "Before you start", "You will have"]);

// A body of one paragraph writes its inline content without the <p>: a page
// takes its first <p> as its description, and the brief can come before it.
function visitInline(generatorState: RstGeneratorState, nodes: ReadonlyArray<RstNode>) {
  const [first] = nodes;
  if (nodes.length === 1 && first instanceof RstParagraph) {
    generatorState.writeLineVisitor(() => generatorState.visitNodes(first.children));
  } else {
    generatorState.visitNodes(nodes);
  }
}

function compileRst(content: string, sourcePath: string) {
  const compiler = new RstToHtmlCompiler();
  const fieldList = compiler.nodeGenerators.get("FieldList") as RstNodeGenerator<"FieldList">;
  compiler.useNodeGenerator({
    nodeType: "FieldList",
    generate(generatorState, node) {
      const items = node.children.filter((child) => child instanceof RstFieldListItem);
      if (items.length !== node.children.length || !items.every((item) => PAGE_BRIEF_FIELDS.has(item.nameText))) {
        fieldList.generate(generatorState, node);
        return;
      }
      generatorState.writeLine('<dl class="page-brief">');
      for (const item of items) {
        generatorState.writeLine(`<dt>${escapeHtml(item.nameText)}</dt>`);
        generatorState.writeLine("<dd>");
        visitInline(generatorState, item.body);
        generatorState.writeLine("</dd>");
      }
      generatorState.writeLine("</dl>");
    },
  });
  // A figure of a `-light.svg` with a `-dark.svg` beside it shows the one that
  // matches the theme. The RST names only the light file, which is what GitHub
  // renders; every other figure renders as usual.
  const figure = compiler.directiveGenerators.get("figure") as RstDirectiveGenerator;
  compiler.useDirectiveGenerator({
    directives: ["figure"],
    generate(generatorState, node) {
      const light = node.initContentText;
      const dark = light.replace(/-light\.svg$/, "-dark.svg");
      if (dark === light || !existsSync(join(docsRoot, dirname(sourcePath), dark))) {
        figure.generate(generatorState, node);
        return;
      }
      const alt = escapeHtml(node.config?.getField("alt")?.replace(/\s+/g, " ").trim() ?? "");
      generatorState.writeLine('<figure class="fig fig-diagram">');
      generatorState.writeLine(`<img class="fig-light" src="${escapeHtml(light)}" alt="${alt}">`);
      generatorState.writeLine(`<img class="fig-dark" src="${escapeHtml(dark)}" alt="${alt}">`);
      if (node.children.length) {
        generatorState.writeLine("<figcaption>");
        visitInline(generatorState, node.children);
        generatorState.writeLine("</figcaption>");
      }
      generatorState.writeLine("</figure>");
    },
  });
  compiler.useDirectiveGenerator({
    directives: ["code", "code-block"],
    generate(generatorState, node) {
      generatorState.writeLine(codeHtml(node));
    },
  });
  // A walkthrough is `.. container:: steps` around an ordinary enumerated
  // list: the compiler writes `<div class="container steps">`, and CSS
  // counters draw the numbered circles and the connector line.
  const container = compiler.directiveGenerators.get("container") as RstDirectiveGenerator;
  compiler.useDirectiveGenerator({
    directives: ["container"],
    generate(generatorState, node) {
      const kind = node.initContentText.trim();
      if (kind === "flow") {
        writeFlow(generatorState, node, sourcePath);
      } else if (kind === "config") {
        writeConfig(generatorState, node, sourcePath);
      } else if (kind === "endpoint") {
        writeEndpoint(generatorState, node, sourcePath);
      } else if (kind === "errors") {
        writeErrors(generatorState, node, sourcePath);
      } else if (kind === "example") {
        writeExample(generatorState, node, sourcePath);
      } else {
        container.generate(generatorState, node);
      }
    },
  });

  const output = compiler.compile(content);
  if (compiler.outputErrors.length > 0) {
    throw new Error(`Could not compile ${sourcePath}: ${compiler.outputErrors.join("; ")}`);
  }
  // The bold field names of an endpoint section (**Request:** and the rest) become small labels above their text.
  // A sentence after a label starts with a capital, as "**Request:** headers ..." reads "Headers ...".
  return output.body.replace(
    /<p>\s*<strong>(Request|Response|Errors|Example):<\/strong>\s*([a-z]?)/g,
    (_, label: string, initial: string) =>
      `<p class="api-field"><span class="api-label">${label}</span>${initial.toUpperCase()}`,
  );
}

// A README renders as on GitHub: GFM, with heading ids from github-slugger, so
// the anchors of the repository's links hold on the site too. Code blocks get
// the highlighting of the RST code directive.
function compileMarkdown(content: string) {
  const slugger = new GithubSlugger();
  const markdown = new Marked({
    gfm: true,
    renderer: {
      heading({ tokens, depth }) {
        const html = this.parser.parseInline(tokens);
        return `<h${depth} id="${escapeHtml(slugger.slug(plainHtml(html)))}">${html}</h${depth}>\n`;
      },
      code({ text, lang }) {
        const language = lang?.match(/^[a-z0-9_+#.-]+/i)?.[0].toLowerCase() ?? "text";
        return (
          highlightedHtml(text, language) ??
          `<pre class="code language-${escapeHtml(language)}">${escapeHtml(text).replace(/\n/g, "&#10;")}</pre>\n`
        );
      },
    },
  });
  return markdown.parse(content, { async: false });
}

function heading(html: string, level: 1 | 2 | 3) {
  const match = html.match(new RegExp(`<h${level} id="([^"]+)">([\\s\\S]*?)</h${level}>`));
  if (!match) return undefined;
  return { id: match[1], title: plainHtml(match[2]) };
}

function tableOfContents(html: string) {
  const items: TocItem[] = [];
  for (const match of html.matchAll(/<h([23]) id="([^"]+)">([\s\S]*?)<\/h\1>/g)) {
    items.push({
      id: match[2],
      title: plainHtml(match[3]),
      level: Number(match[1]) as 2 | 3,
    });
  }
  return items;
}

// Page summaries are independent of the opening paragraph: a walkthrough
// often starts with an introduction that does not describe the whole page.
// Pages without an authored summary continue to use their first paragraph.
const docDescriptions: Partial<Record<string, string>> = {
  "getting-started/intro":
    "Train model weights or update an agent's harness from feedback.",
  "getting-started/quickstart":
    "Record a model call and a report on a laptop, with no GPU.",
  "getting-started/installation":
    "Install the service, GPU training image, or client.",
  "user-guide/use-reef":
    "One workload through the whole loop: call, report, train, serve.",
  "reference/python-protocols":
    "The Python types that a training algorithm reads: a job and its samples.",
  "developer-guide/write-a-recipe":
    "Write a recipe directory that trains on passing runs, test it, and run it on a scenario.",
  "developer-guide/write-an-algorithm":
    "Use JobData to assign an advantage to each trajectory and test the loss without a GPU.",
  "reference/recipe-script-api":
    "Every method of reef_client.recipe: its parameters, its result, its errors and an example.",
  "user-guide/recipes/recipe-directory":
    "A recipe is a directory: an image, a script and a set of permissions. What each file does and how a round runs.",
  "user-guide/recipes/recipe-protocol":
    "The protocol between a recipe and Reef: what a script gets, what it can call in Python or over HTTP, and how a round ends.",
  "user-guide/recipes/recipe-manifest":
    "Every key of recipe.yml: scripts, resources, config, permissions and the schema of reports.",
  "user-guide/recipes/recipe-scripts":
    "The image, the src and tests scripts, and what a script finds in its container.",
  "user-guide/recipes/recipe-data":
    "Train on served calls, imported records, uploaded trajectories or tasks.",
  "user-guide/recipes":
    "Choose a recipe for your workload, feedback and compute budget.",
  "user-guide/evolve-your-harness":
    "A harness recipe directory from its ideas to its code, with GEPA.",
  "user-guide/evolve-your-model":
    "A weight recipe from its ideas to its code, with SDFT.",
  "user-guide/connect-an-agent":
    "Connect a client or a coding agent, and write an adapter.",
  "user-guide/production":
    "Processes, state, training, serving and sandboxes for production.",
  "reference/http-api":
    "Find routes for inference, feedback, scenarios, data and artifacts.",
};

// A navigation entry is a path from docs/; a page's sourcePath is its path in
// the repository.
function loadDoc(navigationPath: string): Doc {
  const sourcePath = posix.normalize(posix.join("docs", navigationPath));
  const source = readFileSync(join(repoRoot, sourcePath), "utf8");
  const content = sourcePath.endsWith(".md") ? compileMarkdown(source) : compileRst(source, navigationPath);
  const title = heading(content, 1)?.title;
  if (!title) throw new Error(`${sourcePath} is missing a level-one heading`);
  const slug = slugFromNavigationPath(navigationPath);
  const description = docDescriptions[slug] ?? plainHtml(content.match(/<p>([\s\S]*?)<\/p>/)?.[1] ?? "");
  return {
    slug,
    title,
    description,
    content,
    sourcePath,
    toc: tableOfContents(content),
  };
}

const docs = navigationSources.flatMap((group) => group.files.map(loadDoc));
const docsBySlug = new Map(docs.map((doc) => [doc.slug, doc]));
const collisions = docs.filter((doc) => docsBySlug.get(doc.slug) !== doc);
if (collisions.length > 0) {
  throw new Error(`Documentation pages with the URL of another page: ${collisions.map((doc) => doc.sourcePath).join(", ")}`);
}
const docsBySourcePath = new Map(docs.map((doc) => [doc.sourcePath, doc]));

export const navigation: NavGroup[] = navigationSources.map((group) => ({
  title: group.title,
  items: group.files.map((navigationPath) => {
    const doc = docsBySlug.get(slugFromNavigationPath(navigationPath));
    if (!doc) throw new Error(`Documentation page not found: ${navigationPath}`);
    return {
      title: doc.title,
      description: doc.description,
      href: `/docs/${doc.slug}`,
      slug: doc.slug,
    };
  }),
}));

// Where /docs sends the reader: the first page of the first group, which is the
// start of the reading order.
export const docsIndexHref = navigation[0].items[0].href;

export function getAllDocs() {
  return docs;
}

export function getDoc(slug: string) {
  return docsBySlug.get(slug);
}

// Where a relative link of the page at sourcePath goes: a file that is a site
// page becomes that page; any other file or directory of the repository becomes
// its GitHub view.
export function resolveDocHref(href: string, sourcePath: string) {
  if (!href || href.startsWith("#") || /^[a-z][a-z0-9+.-]*:/i.test(href)) return href;
  const [pathname, hash] = href.split("#");
  const suffix = hash ? `#${hash}` : "";
  const target = posix.normalize(posix.join(posix.dirname(sourcePath), decodeURIComponent(pathname))).replace(/\/$/, "");
  const page = docsBySourcePath.get(target);
  if (page) return `/docs/${page.slug}${suffix}`;
  const directory = existsSync(join(repoRoot, target)) && statSync(join(repoRoot, target)).isDirectory();
  return `${siteConfig.repository}/${directory ? "tree" : "blob"}/main/${target}${suffix}`;
}

export function getAdjacentDocs(slug: string) {
  const items = navigation.flatMap((group) => group.items);
  const index = items.findIndex((item) => item.slug === slug);
  if (index < 0) return {};
  return { previous: items[index - 1], next: items[index + 1] };
}

export function getSearchDocuments() {
  return docs.map(({ slug, title, description, content }) => ({
    slug,
    title,
    description,
    text: plainHtml(content),
  }));
}
