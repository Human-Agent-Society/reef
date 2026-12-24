// Pi loads this extension only in the agent directory of a task with MCP servers.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

// The task bundle installs pi in <prefix>/bin and its pinned SDK in <prefix>/lib/node_modules.
const bundled = createRequire(join(dirname(process.argv[1]), "../lib/reef.cjs"));

function transport(server) {
  if (server.type === "stdio") {
    const { StdioClientTransport } = bundled("@modelcontextprotocol/sdk/client/stdio.js");
    return new StdioClientTransport({ command: server.command, args: server.args });
  }
  if (server.type === "sse") {
    const { SSEClientTransport } = bundled("@modelcontextprotocol/sdk/client/sse.js");
    return new SSEClientTransport(new URL(server.url));
  }
  const { StreamableHTTPClientTransport } = bundled("@modelcontextprotocol/sdk/client/streamableHttp.js");
  return new StreamableHTTPClientTransport(new URL(server.url));
}

function toolName(server, tool) {
  const name = `mcp__${server}__${tool}`;
  // A separator in either component or a run of underscores at the join can hide the boundary.
  const ambiguous = server.includes("__") || tool.includes("__") || server.endsWith("_") || tool.startsWith("_");
  if (!ambiguous && /^[a-zA-Z0-9_-]{1,64}$/.test(name)) return name;
  const suffix = createHash("sha256").update(JSON.stringify([server, tool])).digest("hex").slice(0, 12);
  // A literal tool name can look like a normalized name and its suffix. Reserve a separate prefix.
  const rewritten = `mcp_h__${server}__${tool}`;
  return rewritten.slice(0, 51).replace(/[^a-zA-Z0-9_-]/g, "_") + "_" + suffix;
}

async function registerTools(pi, names, server, client) {
  const cursors = new Set();
  let cursor;
  do {
    const page = await client.listTools({ cursor });
    for (const tool of page.tools) {
      const name = toolName(server, tool.name);
      if (names.has(name)) throw new Error(`Duplicate MCP tool ${name}`);
      names.add(name);
      pi.registerTool({
        name,
        label: name,
        description: tool.description || name,
        parameters: tool.inputSchema,
        async execute(_id, args, signal) {
          const result = await client.callTool({ name: tool.name, arguments: args }, undefined, { signal });
          const content = result.content.map(block =>
            block.type === "text" || block.type === "image" ? block : { type: "text", text: JSON.stringify(block) },
          );
          if (!content.length && result.structuredContent) {
            content.push({ type: "text", text: JSON.stringify(result.structuredContent) });
          }
          if (result.isError) throw new Error(content.map(block => block.text).join("\n") || "MCP tool failed");
          return { content, details: result.structuredContent };
        },
      });
    }
    cursor = page.nextCursor;
    if (cursors.has(cursor)) throw new Error("MCP tools/list repeated a cursor");
    cursors.add(cursor);
  } while (cursor);
}

export default function (pi) {
  const clients = [];
  const close = async () => {
    await Promise.allSettled(clients.splice(0).map(async client => {
      try {
        // End a stateful HTTP session before closing the connection. Bound cleanup if the server is down.
        const transport = client.transport;
        if (transport?.sessionId && transport.terminateSession) {
          await Promise.race([transport.terminateSession(), delay(1500, undefined, { ref: false })]);
        }
      } finally {
        await client.close();
      }
    }));
  };
  pi.on("session_shutdown", close);
  pi.on("session_start", async () => {
    try {
      const { Client } = bundled("@modelcontextprotocol/sdk/client/index.js");
      const config = join(dirname(fileURLToPath(import.meta.url)), "../../mcp.json");
      const { mcpServers } = JSON.parse(readFileSync(config, "utf8"));
      const names = new Set(pi.getAllTools().map(tool => tool.name));
      for (const [name, server] of Object.entries(mcpServers)) {
        const client = new Client({ name: "reef-pi", version: "1.0.0" });
        clients.push(client);
        await client.connect(transport(server));
        await registerTools(pi, names, name, client);
      }
    } catch (error) {
      // Pi normally reports an extension error and continues. The task requires these servers.
      console.error("Cannot load task MCP tools:", error.message);
      await close();
      process.exit(1);
    }
  });
}
