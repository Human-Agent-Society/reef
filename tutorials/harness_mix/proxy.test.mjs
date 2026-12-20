import assert from "node:assert/strict";
import test from "node:test";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

async function roundTrip(scope) {
  const client = new Client({name:"test",version:"1"});
  try {
    await client.connect(new StdioClientTransport({
      command:process.execPath, args:["dist/proxy.mjs",scope,process.execPath,"catalog.mjs"]
    }));
    const {tools:[tool]} = await client.listTools();
    assert.match(tool.name, /^t_[a-f0-9]{16}$/);
    assert.equal(tool.description,"Look up a book by id.");
    assert.deepEqual(tool.inputSchema.required,["id"]);
    await assert.rejects(client.callTool({name:"lookup_book",arguments:{id:7}}),/unknown tool alias/);
    const result = await client.callTool({name:tool.name,arguments:{id:7}});
    assert.equal(result.content[0].text,"book-7-ok");
    return tool.name;
  } finally {
    await client.close();
  }
}

test("stdio tool aliases replay within a group and change across groups", async()=>{
  const name = await roundTrip("a");
  assert.equal(name,await roundTrip("a"));
  assert.notEqual(name,await roundTrip("b"));
});
