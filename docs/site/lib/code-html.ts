export function escapeHtml(value: string) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

// Keep preformatted text on one physical line through RST indentation.
export function inlineCodeHtml(code: string) {
  return escapeHtml(code).replaceAll("\n", "&#10;");
}
