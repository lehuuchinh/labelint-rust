# labelint for coding agents

`labelint mcp` runs a [Model Context Protocol](https://modelcontextprotocol.io)
server on standard input and output. A coding agent that speaks MCP (Claude
Code, Codex, Gemini CLI, Cursor, VS Code, Antigravity and others) can then
lint a dataset, look at the images behind the issues, and fix labels, using
the plan or API key you already use for the agent. labelint itself needs no
key and sends nothing anywhere: the server runs on your machine, and the agent
sees only what the tools return.

## Set it up

Install labelint so that `labelint` is on your `PATH` (see
[Install](../README.md#install), or `pip install labelint`), then add the
server to your agent. Every agent below starts it as `labelint mcp`. Without
installing, `uvx labelint mcp` works too, with [uv](https://docs.astral.sh/uv/).

**Claude Code**

```sh
claude mcp add labelint -- labelint mcp
```

or, to share it with everyone working on the repository, in `.mcp.json`:

```json
{
  "mcpServers": {
    "labelint": { "command": "labelint", "args": ["mcp"] }
  }
}
```

**Codex**, in `~/.codex/config.toml`:

```toml
[mcp_servers.labelint]
command = "labelint"
args = ["mcp"]
```

**Gemini CLI**, in `~/.gemini/settings.json` or the project's
`.gemini/settings.json`; **Cursor**, in `~/.cursor/mcp.json` or the
project's `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "labelint": { "command": "labelint", "args": ["mcp"] }
  }
}
```

**VS Code**, in `.vscode/mcp.json`:

```json
{
  "servers": {
    "labelint": { "type": "stdio", "command": "labelint", "args": ["mcp"] }
  }
}
```

**Antigravity CLI**

```sh
agy mcp add labelint labelint mcp
```

In headless runs (`agy -p`), agy cannot ask before a tool call and refuses
it. Allow the tools that only read, in `settings.json` or for one run with
`--settings`:

```json
{
  "permissions": {
    "allow": [
      "mcp(labelint/lint)", "mcp(labelint/explain_rule)", "mcp(labelint/show_image)",
      "mcp(labelint/stats)", "mcp(labelint/plan_fixes)"
    ]
  }
}
```

Relative dataset paths start from the directory the agent starts the server
in, usually the project root.

## Tools

| Tool | Changes files | What it does |
| --- | --- | --- |
| `lint` | no | The JSON report of `labelint lint` (settings in `labelint.toml` apply). Long lists are cut to `max_per_rule` issues per rule, and `omitted` counts the rest. `deep: true` also decodes every image to find corrupt files, duplicates and leakage. |
| `explain_rule` | no | What a rule means, how to fix its issues, and whether `plan_fixes` can. |
| `show_image` | no | The image with its labels drawn and numbered as in the report, one object highlighted in red, and a list of the objects. `crop: true` enlarges the area around the object. |
| `stats` | no | The JSON of `labelint stats`. |
| `plan_fixes` | no | The changes `labelint fix` would make, as JSON. |
| `apply_fixes` | yes | Makes those changes in the label files. |
| `split` | writes new lists | A new train/val/test split that keeps related images together, as `labelint split`. A dataset of class folders is copied into a new directory instead. Never overwrites a list or an image. |
| `convert` | writes a new directory | `labelint convert` to YOLO, COCO, Pascal VOC or, for videos, MOT. The source is not changed. |

The tools carry the MCP hints `readOnlyHint` and `destructiveHint`, so an
agent can let the read-only ones run on their own and ask you before
`apply_fixes`. The server tells the agent to show you the plan before it
applies fixes, and to change other labels only when you agree.

Each tool runs the `labelint` binary with the matching command, so the
answers are exactly what the command line prints with `--output json`.

## What a session looks like

1. The agent calls `lint` and gets, say, a duplicate box, a box past the
   border and a class id that does not exist.
2. For each issue it calls `show_image` with the issue's `image` and
   `annotation`, and looks at the picture: is there one object or two? Which
   class is it?
3. It calls `plan_fixes`, shows you the duplicate removal and the clip, and
   calls `apply_fixes` when you agree.
4. For the unknown class id, which needs a decision, it tells you what the
   object is and proposes an edit to the label line.
5. It calls `lint` again to check.

## For `AGENTS.md`

To tell any agent working in your repository how to treat the dataset, add
something like this to `AGENTS.md` (or `CLAUDE.md`, `GEMINI.md`):

```markdown
## Datasets

The training data in `datasets/` is checked with labelint (`labelint lint
datasets/my-data/data.yaml`, or the labelint MCP tools).

- Before you change labels, lint the dataset; after, lint it again.
- `labelint fix` (`plan_fixes` / `apply_fixes`) makes the fixes that have one
  right answer. Show me the plan before applying it.
- For anything else, look at the image first (`labelint show` or
  `show_image`), and ask me before you change a label.
- Never move images between train and val by hand; use `labelint split`.
```
