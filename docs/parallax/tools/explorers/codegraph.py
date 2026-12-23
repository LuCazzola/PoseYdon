"""CodeGraph (github.com/colbymchenry/codegraph, MIT): a local index of the code, asked from the
command line. Everything parallax knows about this tool is in this file; `explorer.py` says what
each name means. Checked against CodeGraph 1.6.7."""
import json

COMMAND = "codegraph"
VERSION = "1.6.7"
# Its own bundle, with no need for Node. It goes to ~/.codegraph, with a link in ~/.local/bin.
INSTALL = ("curl -fsSL https://raw.githubusercontent.com/colbymchenry/codegraph/v{version}/install.sh"
           " | CODEGRAPH_VERSION=v{version} sh")
BIN = "~/.codegraph/current/bin"
INDEX = ".codegraph"
# Its telemetry is on by default. No daemon: a command must leave nothing running behind it.
ENV = {"CODEGRAPH_TELEMETRY": "0", "DO_NOT_TRACK": "1", "CODEGRAPH_NO_DAEMON": "1"}

VERSION_ARGS = ["--version"]
TELEMETRY_ARGS = ["telemetry"]
BUILD_ARGS = ["init", "--yes", "--local-only"]  # --local-only: git ignores the index in each clone
REFRESH_ARGS = ["sync", "--quiet"]


def ask_args(question):
    return ["explore", "--", question]


def telemetry_is_off(output):
    return "telemetry: disabled" in output.lower()


def problems(repo):
    """What this repository's own files set up wrongly: a server for it that sends telemetry."""
    path = repo / ".mcp.json"
    try:
        servers = json.loads(path.read_text()).get("mcpServers", {}) if path.is_file() else {}
        found = [name for name, server in servers.items()
                 if COMMAND in " ".join([str(server.get("command", "")), *map(str, server.get("args", []))])
                 and "--no-telemetry" not in server.get("args", [])]
    except (ValueError, AttributeError, TypeError):
        return [".mcp.json: cannot read it"]
    return [f".mcp.json: the server `{name}` sends telemetry: add \"--no-telemetry\" to its `args`" for name in found]
