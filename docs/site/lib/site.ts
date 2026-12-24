export const siteConfig = {
  title: "Reef — Infrastructure for continually self-improving agents",
  description: "Open-source infrastructure for continually self-improving agents. An agent is a harness and a model: Reef records its calls and feedback, trains new weights or a new harness, and serves each version.",
  repository: "https://github.com/Human-Agent-Society/reef",
  repoName: "Human-Agent-Society/reef",
  // The canonical origin for sitemap, robots, canonical links, and Open Graph.
  // Vercel previews override it with their own host so shared previews resolve.
  url:
    process.env.NEXT_PUBLIC_SITE_URL
    ?? (process.env.VERCEL_PROJECT_PRODUCTION_URL ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}` : "https://reefinfra.ai"),
} as const;
