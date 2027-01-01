// Preserve literal text and never manufacture a match across a message, part or argument boundary.
export function messageTexts(message) {
  const parts = Array.isArray(message.content) ? message.content : [message.content];
  const texts = parts.map(part => typeof part === "string" ? part : part?.text);
  for (const call of message.tool_calls ?? []) {
    texts.push(call.function?.name);
    let args = call.function?.arguments;
    if (typeof args === "string") {
      try {
        args = JSON.parse(args);
      } catch (error) {
        // A malformed call still exposes its original argument text to the model.
        if (!(error instanceof SyntaxError)) throw error;
      }
    }
    const pending = [args];
    while (pending.length) {
      const value = pending.pop();
      if (value !== null && typeof value === "object") {
        for (const child of Object.values(value)) pending.push(child);
      } else if (value !== undefined) {
        texts.push(String(value));
      }
    }
  }
  return texts.filter(value => typeof value === "string");
}
