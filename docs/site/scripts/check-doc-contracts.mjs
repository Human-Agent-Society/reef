import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const docsRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const repoRoot = resolve(docsRoot, "..");

function read(path) {
  return readFileSync(resolve(repoRoot, path), "utf8").replace(/\r\n/g, "\n");
}

const configSource = read("recipes/basic/local-sglang.yaml");
const routesDirectory = resolve(repoRoot, "reef/control/api/routes");
const homeSource = read("docs/site/app/page.tsx");
const httpApiPages = readdirSync(resolve(repoRoot, "docs/reference"))
  .filter((name) => /^http-api.*\.rst$/.test(name))
  .map((name) => `docs/reference/${name}`);
const rootReadme = read("README.md");

function readRouteFiles(directory) {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = resolve(directory, entry.name);
    if (entry.isDirectory()) {
      return readRouteFiles(path);
    }
    if (entry.isFile() && entry.name.endsWith(".py")) {
      return [path];
    }
    return [];
  });
}

const documentationExtensions = new Set([".md", ".mdx", ".rst", ".tsx", ".svg"]);
const sourceExtensions = new Set([".py"]);
const terminologyExcludedDirectories = new Set([
  ".next",
  ".vercel",
  "node_modules",
  "out",
  "public",
  "logo-concepts",
  "tttd",
]);

function readTerminologyFiles(directory, extensions) {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = resolve(directory, entry.name);
    if (entry.isDirectory()) {
      return terminologyExcludedDirectories.has(entry.name)
        ? []
        : readTerminologyFiles(path, extensions);
    }
    if (!entry.isFile()) return [];
    const extension = entry.name.slice(entry.name.lastIndexOf("."));
    return extensions.has(extension) ? [path] : [];
  });
}

// The routes of every app, the routes that every app shares (``reef/core/http/web.py``: ``/healthz``), the model routes
// and the routed inference app's ``/readyz``. tests/contributing/test_http_api_docs.py checks the routes of the
// built apps, which include the routes that this scan of literal paths cannot read.
const routeFiles = [
  ...readRouteFiles(routesDirectory),
  ...["reef/core/http/web.py", "reef/inference/api/service.py", "reef/inference/api/routed.py"].map((path) =>
    resolve(repoRoot, path),
  ),
];
const routeSource = routeFiles.map(read).join("\n");

const serviceConfig = configSource.match(/^reef:\s*\n((?:[ \t]+.*\n?)*)/m)?.[1];
const port = serviceConfig?.match(/^[ \t]+port:\s*["']?(\d+)/m)?.[1];
if (!port) {
  throw new Error("Could not derive the Reef port from recipes/basic/local-sglang.yaml");
}

// A parameter whose matcher lists literal choices, {route:chat/completions}, is one docs path per choice; any other
// matcher, {step:\d{1,9}}, is the docs heading's {step}.
// A signed download (``add_signed_download(app, "...", handler)``) is a GET route too.
function documentedPaths(path) {
  const choice = path.match(/\{(\w+):([\w/-]+(?:\|[\w/-]+)*)\}/);
  if (choice) return choice[2].split("|").flatMap((value) => documentedPaths(path.replace(choice[0], value)));
  return [path.replace(/\{(\w+):(?:[^{}]|\{[^{}]*\})*\}/g, "{$1}")];
}
// Recipe routes use the same named paths as installed clients. Read their declarations without importing Reef.
const recipePaths = new Map(
  [...read("reef/protocol/recipe/commands.py").matchAll(/^(RECIPE_\w+_ROUTE) = "([^"]+)"/gm)].map(
    ([, name, path]) => [name, path],
  ),
);
const recipeRoutes = [...routeSource.matchAll(/app\.router\.add_(get|post|put|delete)\(\s*(RECIPE_\w+_ROUTE),/g)].map(
  ([match, method, name]) => {
    const path = recipePaths.get(name);
    if (!path) throw new Error("Missing recipe route declaration for " + name);
    return [match, method, path];
  },
);
const routes = [
  ...recipeRoutes,
  ...routeSource.matchAll(/app\.router\.add_(get|post|put|delete)\(\s*r?"([^"]+)"/g),
  ...[...routeSource.matchAll(/add_signed_download\(app, r?"([^"]+)"/g)].map(([match, path]) => [match, "get", path]),
].flatMap(([, method, path]) =>
  documentedPaths(path).map((documented) => ({ method: method.toUpperCase(), path: documented })),
);
if (!routes.length) throw new Error("Could not derive aiohttp routes from reef/control/api/routes");

const health = routes.find(({ method, path }) => method === "GET" && path.includes("health"))?.path;
if (!health) throw new Error("Could not derive the Reef health route");

const failures = [];
if (!homeSource.includes("reef serve -c recipes/basic/local-sglang.yaml")) {
  failures.push("docs/site/app/page.tsx must start Reef with the bundled config");
}
if (!homeSource.includes(`localhost:${port}${health}`)) {
  failures.push(`docs/site/app/page.tsx must use localhost:${port}${health}`);
}
if (!rootReadme.includes(`127.0.0.1:${port}${health}`)) {
  failures.push(`README.md must use 127.0.0.1:${port}${health}`);
}
// Each route opens one section of an HTTP API page: an endpoint block holding ``METHOD /path`` under its title.
const endpointHeadings = new Set(
  httpApiPages.flatMap((page) =>
    [...read(page).matchAll(/^\.\. container:: endpoint\n\n   ``((?:GET|POST|PUT|DELETE) \/[^`\s]*)``$/gm)].map(
      ([, endpoint]) => endpoint,
    ),
  ),
);
for (const { method, path } of routes) {
  if (!endpointHeadings.has(`${method} ${path}`)) {
    failures.push(`no docs/reference/http-api*.rst endpoint block names \`\`${method} ${path}\`\``);
  }
}

const terminologyFiles = [
  resolve(repoRoot, "README.md"),
  resolve(repoRoot, "README.zh.md"),
  ...readTerminologyFiles(resolve(repoRoot, "docs"), documentationExtensions),
  ...readTerminologyFiles(resolve(repoRoot, "recipes"), documentationExtensions),
  ...readTerminologyFiles(resolve(repoRoot, "reef"), documentationExtensions),
  ...readTerminologyFiles(resolve(repoRoot, "tutorials"), documentationExtensions),
];
const droppedConcepts = [
  ["evidence", /\bevidence\b/i],
  ["lineage", /\blineage\b/i],
  ["attribution", /\battribution\b/i],
  ["execution runtime", /\bexecution runtime\b/i],
  ["Track A / Track B", /\bTrack [AB]\b/i],
  ["scored records", /\bscored records\b/i],
  // Absolute serving claims — the copy says "continues throughout" /
  // "keeps serving", never a "never" (diagrams included).
  ["never stops", /\bnever stops\b/i],
  ["never pauses", /\bnever pauses\b/i],
];
for (const path of terminologyFiles) {
  const source = readFileSync(path, "utf8");
  for (const [name, pattern] of droppedConcepts) {
    if (pattern.test(source)) {
      failures.push(`${relative(repoRoot, path)} uses dropped concept ${name}`);
    }
  }
}

const droppedIdentifiers = [
  ["execution_runtime", /\bexecution_runtime\b/],
  ["ScenarioLineage", /\bScenarioLineage\b/],
  ["scenario.lineage module", /reef\.scenario\.lineage/],
  ["evidence progress key", /["']evidence["']\s*:/],
  ["scored records", /\bscored records\b/i],
  // Records vocabulary unification (AgentData* -> AgentRecord/RecordStore/...).
  ["AgentData", /\bAgentData\b/],
  ["AgentDataStore", /\bAgentDataStore\b/],
  ["AgentDataCodec", /\bAgentDataCodec\b/],
  ["AgentDataConflict", /\bAgentDataConflict\b/],
  // The codec was inlined into RecordStore as private methods; the class
  // exists under neither the old nor the renamed name.
  ["RecordCodec", /\bRecordCodec\b/],
  // Earlier surface-runtime spellings stay removed.
  ["SurfaceRuntime", /\bSurfaceRuntime\b/],
  ["TrainingSurfaceRuntime", /\bTrainingSurfaceRuntime\b/],
  // The old pairing interlock base's candidate type; the record-to-sample stage
  // for reported feedback replaced it (the recipes' stage class names survive as adapters).
  ["PairedCandidate", /\bPairedCandidate\b/],
  // The online_grpo example arm is gone. This scan covers reef/**.py only, so the
  // identifier stays mentionable in docs and benchmark history notes.
  ["online_grpo", /\bonline_grpo\b/],
];
for (const path of readTerminologyFiles(resolve(repoRoot, "reef"), sourceExtensions)) {
  const source = readFileSync(path, "utf8");
  for (const [name, pattern] of droppedIdentifiers) {
    if (pattern.test(source)) {
      failures.push(`${relative(repoRoot, path)} uses dropped identifier ${name}`);
    }
  }
}

// Check filenames, identifiers, and embedded UI copy as well as prose. Git's
// file list includes new work and respects ignore rules, so generated output
// and installed dependencies do not need directory-name exceptions here.
const simplifiedTerminology = [
  ["ledger", /ledger/i],
  ["sidecar", /sidecar/i],
  ["provenance", /provenance/i],
  ["evidence", /evidence/i],
  ["host plane", /host[ _-]?plane/i],
  ["spill", /spill/i],
  ["HeadSink", /headsink/i],
];
// These existing model prompts keep their original wording. Ignore only their
// string contents; names, surrounding code, comments, and filenames still count.
const preservedModelPrompts = new Map([
  [
    // Native Codex prompts must match the pinned CLI; keep catalog keys and other values checked.
    "reef/harness/adapters/codex/bundled_models.json",
    /(^[ \t]*"(?:base_instructions|persistent_instructions|instructions_template|classifier_instructions|policy|policy_template)": ")((?:[^"\\\n]|\\.)*)(")/gm,
  ],
  [
    "recipes/openclawrl/prm.py",
    /(^_JUDGE_SYSTEM_PROMPT = \(\n)((?:[ \t]+(?:"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')[ \t]*\n)+)(\))/gm,
  ],
  [
    "recipes/meta_harness/results/reef_harness.py",
    /(^[ \t]+_REVIEW_GATE = """)([\s\S]*?)(""")/gm,
  ],
]);

function terminologySource(path, source) {
  // The naming policy must list the words it restricts; keep the rest of the
  // instructions checked, including wording outside this explicit example list.
  if (path === "AGENTS.md" || path === "CLAUDE.md") {
    source = source.replace(
      /(^In particular, avoid terms such as:\n\n)((?:- [^\n]+\n)+)/gm,
      (_, prefix, examples) => prefix + examples.replace(/[^\n]/g, " "),
    );
  }
  // Preserve SR's JSON field spelling only at its wire boundary and in its tests.
  // Surrounding text and identifiers still follow the repository's terminology.
  if ([
    "reef/routing/preview.py",
    "tests/routing/routing_fakes.py",
    "tests/routing/test_routing_preview.py",
    "tests/routing/test_routing.py",
  ].includes(path)) {
    source = source.replace(/(["'])selection_provenance(?=\1|\.)/g, "$1selection_metadata");
  }
  const prompt = preservedModelPrompts.get(path);
  if (!prompt) return source;
  // Keep newlines so failures below still point to the original source lines.
  return source.replace(prompt, (_, prefix, text, suffix) => prefix + text.replace(/[^\n]/g, " ") + suffix);
}

const repositoryFiles = new Set(
  execFileSync("git", ["ls-files", "--cached", "--others", "--exclude-standard", "-z"], {
    cwd: repoRoot,
    encoding: "utf8",
  }).split("\0").filter(Boolean),
);
const terminologyCheckPath = relative(repoRoot, fileURLToPath(import.meta.url)).replaceAll("\\", "/");
for (const path of repositoryFiles) {
  // This file defines the rejected spellings. Dependency lockfiles describe
  // external packages whose names are outside Reef's control.
  if (path === terminologyCheckPath || /(?:^|\/)(?:package-lock\.json|[^/]+\.lock)$/.test(path)) continue;
  const absolutePath = resolve(repoRoot, path);
  if (!existsSync(absolutePath) || !statSync(absolutePath).isFile()) continue;
  const contents = readFileSync(absolutePath);
  if (contents.includes(0)) continue;
  const lines = terminologySource(path, contents.toString("utf8").replace(/\r\n/g, "\n")).split("\n");
  for (const [name, pattern] of simplifiedTerminology) {
    if (pattern.test(path)) {
      failures.push(`${path} uses unclear terminology ${name} in its filename`);
    }
    const line = lines.findIndex((text) => pattern.test(text));
    if (line !== -1) {
      failures.push(`${path}:${line + 1} uses unclear terminology ${name}`);
    }
  }
}

const glossarySource = read("docs/reference/glossary.rst");
const glossaryTerms = [
  "Scenario",
  "Receipt",
  "Report",
  "Feedback",
  "Recipe",
  "Recipe reference",
  "Algorithm",
  "Snapshot chain",
  "Artifact",
  "Component",
  "Harness",
  "Runtime",
  "Skill",
  "OpenClaw-RL",
  "SAO",
  "TTT-Discover",
];
for (const term of glossaryTerms) {
  const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  if (!new RegExp(`(?:^|\\n)${escaped}\\n-+\\n`).test(glossarySource)) {
    failures.push(`docs/reference/glossary.rst must define ${term} as a section heading`);
  }
}

if (failures.length) {
  console.error(`Documentation contract failures:\n${failures.join("\n")}`);
  process.exitCode = 1;
} else {
  console.log(`Docs match the bundled Reef port ${port} and ${routes.length} Reef routes.`);
}
