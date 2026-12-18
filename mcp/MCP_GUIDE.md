# MCP Servers Integration Guide

MCP (Model Context Protocol) servers add external tools to the agent. They are configured in `config/mcp_servers.json` or via the Settings API.

## Available MCP Servers

### Built-in Options

| Server | Transport | Description |
|--------|-----------|-------------|
| **@modelcontextprotocol/server-filesystem** | stdio | Read/write files, list directories |
| **@modelcontextprotocol/server-git** | stdio | Git operations (commit, branch, diff) |
| **@modelcontextprotocol/server-memory** | stdio | Persistent memory operations |
| **@modelcontextprotocol/server-brushland** | stdio | Bash/Shell commands |

## Configuration Format

```json
{
  "fileserver": {
    "enabled": true,
    "command": "npx",
    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/workspace", "/home/user"],
    "env": {}
  },
  "gitserver": {
    "enabled": true,
    "command": "npx",
    "args": ["-y", "@modelcontextprotocol/server-git"],
    "env": {}
  }
}
```

## Transport Types

### Stdio (local servers)
```json
{
  "enabled": true,
  "command": "npx",
  "args": ["-y", "@modelcontextprotocol/server-filesystem", "/workspace"],
  "env": {"DEBUG": "1"}
}
```

### HTTP/SSE (remote servers)
```json
{
  "enabled": true,
  "url": "http://localhost:8080/sse",
  "headers": {"Authorization": "Bearer YOUR_TOKEN"}
}
```

## Quick Setup

1. **Install MCP servers with npx:**
   ```bash
   npm install -g @modelcontextprotocol/server-filesystem
   npm install -g @modelcontextprotocol/server-git
   ```

2. **Add to config.yaml:**
   ```yaml
   mcp_servers:
     filesystem:
       enabled: true
       command: npx
       args: [-y, @modelcontextprotocol/server-filesystem, /workspace]
   ```

3. **Tools are automatically registered** when MCP servers connect

## Tool Naming Convention

- `mcp_<server>_<tool>_<hash>` - Example: `mcp_fileserver_read_file_abc123`

## Common MCP Tools

After connecting a filesystem server, you'll have tools like:
- `mcp_fileserver_read_file` - Read file contents
- `mcp_fileserver_write_file` - Write/create files
- `mcp_fileserver_list_directory` - List directory contents
- `mcp_fileserver_file_search` - Search for files by pattern