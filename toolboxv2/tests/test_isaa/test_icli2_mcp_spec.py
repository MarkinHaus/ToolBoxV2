# -*- coding: utf-8 -*-
"""/mcp in der icli2: connect.parse_mcp_spec liest Einzeiler und .mcp.json-JSON (rein, ohne Agent)."""
import pytest

from toolboxv2.mods.isaa.extras.icli2.connect import parse_mcp_spec

SCULTA = {"command": "npx", "args": ["-y", "-p", "sculta-3d", "sculta-mcp"], "transport": "stdio", "env": {}}

GANZE_DATEI = '''{
  "mcpServers": {
    "sculta": {
      "command": "npx",
      "args": ["-y", "-p", "sculta-3d", "sculta-mcp"]
    }
  }
}'''
# nur der Server-Abschnitt, so wie er aus der Datei kopiert wird (mit den schliessenden Klammern dahinter)
ABSCHNITT = '''"sculta": {
      "command": "npx",
      "args": ["-y", "-p", "sculta-3d", "sculta-mcp"]
    }
  }'''


@pytest.mark.parametrize("spec", [GANZE_DATEI, ABSCHNITT, ABSCHNITT + "\n}", ABSCHNITT.rsplit("}", 1)[0],
                                  ABSCHNITT.rsplit("}", 1)[0] + ",",
                                  '{"sculta": {"command": "npx", "args": ["-y", "-p", "sculta-3d", "sculta-mcp"]}}',
                                  '{"name": "sculta", "command": "npx", "args": ["-y", "-p", "sculta-3d", "sculta-mcp"]}',
                                  '[{"name": "sculta", "command": "npx", "args": "-y -p sculta-3d sculta-mcp"}]',
                                  '{"mcp": {"servers": [{"name": "sculta", "command": "npx", "args": ["-y", "-p", "sculta-3d", "sculta-mcp"]}]}}',
                                  "sculta npx -y -p sculta-3d sculta-mcp"])
def test_sculta_forms(spec):
    assert parse_mcp_spec(spec) == {"sculta": SCULTA}


def test_env_json_and_oneliner():
    got = parse_mcp_spec('"s": {"command": "npx", "args": [], "env": {"API_KEY": "x", "PORT": 8080}}')
    assert got["s"]["env"] == {"API_KEY": "x", "PORT": "8080"}
    got = parse_mcp_spec("s API_KEY=x 'MSG=a b' npx -y pkg A=1")
    assert got == {"s": {"command": "npx", "args": ["-y", "pkg", "A=1"], "transport": "stdio",
                         "env": {"API_KEY": "x", "MSG": "a b"}}}


def test_http():
    assert parse_mcp_spec("w http://localhost:8000/mcp") == \
        {"w": {"command": "", "args": [], "transport": "http", "env": {}, "url": "http://localhost:8000/mcp"}}
    got = parse_mcp_spec('{"mcpServers": {"w": {"type": "streamable-http", "url": "https://h/mcp", "headers": {"A": "b"}}}}')
    assert got["w"]["transport"] == "http" and got["w"]["headers"] == {"A": "b"}


def test_several_servers():
    got = parse_mcp_spec('{"mcpServers": {"a": {"command": "x"}, "b": {"url": "http://h/mcp"}}}')
    assert list(got) == ["a", "b"] and got["b"]["transport"] == "http"


@pytest.mark.parametrize("spec,msg", [
    ("", "Keine Angabe"), ("nurname", "Beispiel"), ("s A=1", "Befehl fehlt"),
    ('{"s": {"args": []}}', '"command" fehlt'), ('{"s": {"command": "x", "args": 5}}', '"args"'),
    ('{"s": {"command": "x", "env": ["A"]}}', '"env"'), ('{"s": {"type": "sse", "url": "http://h"}}', "sse"),
    ('{"s": {"type": "ws", "command": "x"}}', "unbekannter Transport"), ('{"a b": {"command": "x"}}', "Servername"),
    ('{"s": {"url": "ftp://h"}}', '"url"'), ('{"s": ', "JSON nicht lesbar"), ('{"mcpServers": {}}', "Keine MCP-Server"),
    ('[{"command": "x"}]', '"name"'), ('{"s": 1}', "Keine MCP-Server"),
])
def test_errors_explain(spec, msg):
    with pytest.raises(ValueError) as e:
        parse_mcp_spec(spec)
    assert msg in str(e.value)
