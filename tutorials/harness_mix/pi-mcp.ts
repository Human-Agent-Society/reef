// Pi extension. The pilot assumes static stdio tools and text results.
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

export default function (pi: any) {
  const clients: Client[] = [];
  pi.on("session_shutdown", async () => {
    await Promise.allSettled(clients.map((c) => c.close()));
  });
  pi.on("session_start", async () => {
    const servers = JSON.parse(process.env.MIX_STDIO || "[]");
    const seen = new Set(pi.getAllTools().map((t: any) => t.name));
    for (const s of servers) {
      if (s.transport !== "stdio") throw new Error("stdio only");
      const client = new Client({ name: "mix-pi", version: "0.1.0" });
      clients.push(client);
      await client.connect(
        new StdioClientTransport({ command: s.command, args: s.args }),
      );
      let cursor: string | undefined;
      const visited = new Set();
      do {
        if (visited.has(cursor)) throw new Error("repeated cursor");
        visited.add(cursor);
        const page = await client.listTools({ cursor });
        for (const tool of page.tools) {
          const name = s.name + "__" + tool.name;
          if (seen.has(name)) throw new Error("duplicate Pi tool");
          seen.add(name);
          pi.registerTool({
            name,
            label: name,
            description: tool.description || name,
            parameters: tool.inputSchema,
            async execute(_id: string, args: any, signal: AbortSignal) {
              const result = await client.callTool(
                { name: tool.name, arguments: args },
                undefined,
                { signal },
              );
              if (
                !Array.isArray(result.content) ||
                result.content.some((b) => b.type !== "text")
              )
                throw new Error("text content required");
              if (result.isError)
                throw new Error(result.content.map((b) => b.text).join("\n"));
              return { content: result.content, details: {} };
            },
          });
        }
        cursor = page.nextCursor;
      } while (cursor);
    }
  });
}
