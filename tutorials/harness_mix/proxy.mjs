// One stdio tools-only proxy per server per rollout. Snapshot the catalog once.
import { createHash } from "node:crypto";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";

const [scope, command, ...args] = process.argv.slice(2);
if (!scope || !command) throw new Error("expected scope command [args...]");
const identity = { name: "reef-mix", version: "0.1.0" };
const remote = new Client(identity);
const local = new Server(identity, { capabilities: { tools: {} } });
const names = new Map(),
  tools = [];
try {
  await remote.connect(new StdioClientTransport({ command, args }));
  let cursor;
  const seen = new Set();
  do {
    if (seen.has(cursor)) throw new Error("repeated cursor");
    seen.add(cursor);
    const page = await remote.listTools({ cursor });
    for (const tool of page.tools) {
      const name =
        "t_" +
        createHash("sha256")
          .update(JSON.stringify([scope, tool.name]))
          .digest("hex")
          .slice(0, 16);
      if (names.has(name)) throw new Error("duplicate alias");
      names.set(name, tool.name);
      tools.push({ ...tool, name });
    }
    cursor = page.nextCursor;
  } while (cursor);
  local.setRequestHandler(ListToolsRequestSchema, async () => ({ tools }));
  local.setRequestHandler(
    CallToolRequestSchema,
    async ({ params }, { signal }) => {
      if (!names.has(params.name)) throw new Error("unknown tool alias");
      return remote.callTool(
        { ...params, name: names.get(params.name) },
        undefined,
        { signal },
      );
    },
  );
  local.onclose = () => void remote.close();
  await local.connect(new StdioServerTransport());
  process.stdin.once("end", () => void local.close());
} catch (err) {
  await remote.close();
  throw err;
}
