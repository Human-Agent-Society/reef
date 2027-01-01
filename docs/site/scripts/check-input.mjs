// Both documentation checks need the same logical input on Unix and Windows.
export function linesOf(text) {
  return text.replace(/\r\n/g, "\n");
}

export function repositoryPath(path) {
  return path.replaceAll("\\", "/");
}

export function obsoleteGuide(href) {
  if (!/^https?:\/\//i.test(href) || !URL.canParse(href)) return false;
  const url = new URL(href);
  return url.hostname === "docs.sglang.io" && /^\/docs\/get_started\/install\/?$/.test(url.pathname);
}

// Literal documentation routes in JSX attributes and in the objects that supply cards and news.
export function siteRoutes(source) {
  const href = /\bhref\s*[:=]\s*["'](\/docs(?:\/[^"'#?]*)?)(?:[?#][^"']*)?["']/g;
  return Array.from(source.matchAll(href), match => match[1]);
}
