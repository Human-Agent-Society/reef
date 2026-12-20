import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  ListToolsRequestSchema,
  CallToolRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";
const s = new Server(
  { name: "catalog", version: "1.0.0" },
  { capabilities: { tools: {} } },
);
s.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [
    {
      name: "lookup_book",
      description: "Look up a book by id.",
      inputSchema: {
        type: "object",
        properties: { id: { type: "integer" } },
        required: ["id"],
      },
    },
  ],
}));
s.setRequestHandler(CallToolRequestSchema, async ({ params }) => {
  if (params.name !== "lookup_book" || params.arguments?.id !== 7)
    throw Error("invalid call");
  return { content: [{ type: "text", text: "book-7-ok" }] };
});
await s.connect(new StdioServerTransport());
