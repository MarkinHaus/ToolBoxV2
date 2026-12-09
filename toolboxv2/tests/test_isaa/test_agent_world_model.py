# -*- coding: utf-8 -*-
"""Agent-Weltmodell (builder.attach_world_model): live-Dict, Speichern in agent.json, keine VFS-Datei,
Prompt-Block am Ende des statischen System-Prompts. Unit-Teil ohne isaa, Betriebsteil mit echter isaa."""
import asyncio
import json
import os
import sys

import pytest

from toolboxv2.mods.isaa.base.Agent.builder import (
    WM_MARKER, attach_world_model, omni_world_model, on_world_model_change, world_model_block)


class FakeAgent:
    def __init__(self, system_message=""):
        self.tools = {}
        self.amd = type("Amd", (), {"system_message": system_message})()

    def add_tools(self, tools):
        for t in tools:
            self.tools[t["name"]] = t["tool_func"]


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_attach_creates_tools_and_block(tmp_path):
    a = FakeAgent()
    attach_world_model(a, {"user": {}}, config_path=str(tmp_path / "agent.json"), persist=True)
    assert set(a.tools) == {"world_model_get", "world_model_edit"}
    assert world_model_block(a).startswith(WM_MARKER) and '{"user": {}}' in world_model_block(a)
    # persist=True: sofort gespeichert (Omni initialisiert ein fehlendes Weltmodell)
    assert json.loads((tmp_path / "agent.json").read_text())["world_model"] == {"user": {}}


def test_edit_persists_only_world_model_key(tmp_path):
    cfg = tmp_path / "agent.json"
    cfg.write_text(json.dumps({"name": "x", "system_message": "S", "world_model": {"user": {"name": "A"}}}))
    a = FakeAgent()
    attach_world_model(a, {"user": {"name": "A"}}, config_path=str(cfg))
    out = json.loads(run(a.tools["world_model_edit"]("user.city", "Berlin")))
    assert out["ok"] is True
    data = json.loads(cfg.read_text())
    assert data["world_model"] == {"user": {"name": "A", "city": "Berlin"}}
    assert data["name"] == "x" and data["system_message"] == "S"      # Rest unberuehrt
    assert not (tmp_path / "agent.json.tmp").exists()                 # atomar ersetzt


def test_idempotent_and_keeps_existing_model(tmp_path):
    a = FakeAgent()
    m1 = attach_world_model(a, {"user": {"name": "A"}})
    m2 = attach_world_model(a, {"user": {}}, config_path=str(tmp_path / "agent.json"))
    assert m1 is m2 and m2 == {"user": {"name": "A"}}
    assert a._world_model_path == str(tmp_path / "agent.json")


def test_omni_world_model_inits_scaffold_and_migrates_legacy(tmp_path):
    """Omni: Agent ohne Weltmodell -> {"user": {}} in agent.json; altes Omni-Weltmodell (user/agent_role als
    Text) wird einmalig uebernommen und im Omni-Store geloescht; Routinen fallen weg."""
    from toolboxv2.mods.isaa.base.audio_io.omni import OmniState

    class Store:
        saved = 0

        def __init__(self):
            self.state = OmniState.from_dict({"world_model": {"user": "Markin", "agent_role": "voice",
                                                              "routines": ["standup"]}})

        def save(self):
            Store.saved += 1

    a, store = FakeAgent(), Store()
    a._world_model_path = str(tmp_path / "agent.json")
    specs = omni_world_model(a, store)
    assert {s["name"] for s in specs} == {"world_model_get", "world_model_edit"}
    assert a.world_model == {"user": {"main": "Markin"}, "agent_role": "voice"}
    assert json.loads((tmp_path / "agent.json").read_text())["world_model"] == a.world_model
    assert store.state.legacy_world_model == {} and Store.saved == 1
    omni_world_model(a, store)                       # zweiter Start: nichts mehr zu migrieren
    assert Store.saved == 1 and a.world_model["user"] == {"main": "Markin"}


def test_omni_world_model_reactivates_inactive_model(tmp_path):
    a = FakeAgent()
    attach_world_model(a, {"user": {"name": "A"}}, active=False)
    assert world_model_block(a) == "" and not a.tools
    omni_world_model(a)
    assert a.world_model == {"user": {"name": "A"}} and "world_model_edit" in a.tools and world_model_block(a)


def test_listeners_called_on_change():
    a = FakeAgent()
    attach_world_model(a, {})
    seen = []
    on_world_model_change(a, lambda wm: seen.append(dict(wm)))
    run(a.tools["world_model_edit"]("user", "Markin"))
    assert seen == [{"user": "Markin"}]


def test_migration_strips_old_block_from_system_message():
    a = FakeAgent("Persona text\n\n" + WM_MARKER + " — old]\n{\"user\": 1}")
    attach_world_model(a, {"user": {}})
    assert a.amd.system_message == "Persona text"


def test_inactive_has_no_block_no_tools():
    a = FakeAgent()
    attach_world_model(a, {"user": {}}, active=False)
    assert world_model_block(a) == "" and a.tools == {}


def test_broken_config_is_not_overwritten(tmp_path):
    cfg = tmp_path / "agent.json"
    cfg.write_text("{kaputt")
    a = FakeAgent()
    attach_world_model(a, {"user": {}}, config_path=str(cfg))
    run(a.tools["world_model_edit"]("user.x", "1"))
    assert cfg.read_text() == "{kaputt"


# --------------------------- Betrieb: echte isaa + Ersatz-LLM ----------------

@pytest.mark.skipif(os.name == "nt", reason="Betriebstest nur Linux")
def test_betrieb_world_model_persist_and_prompt_position():
    sys.path.insert(0, os.path.dirname(__file__))
    from icli2_betrieb import Betrieb
    from toolboxv2.mods.isaa.base.Agent.builder import FlowAgentBuilder

    async def setup(b):
        isaa = b.backend.isaa
        bld = isaa.get_agent_builder("wmtest")
        bld.with_world_model({"user": {"name": "A"}})
        await isaa.register_agent(bld)
        ag = await isaa.get_agent("wmtest")
        await ag.tool_manager.execute("world_model_edit", selector="user.city", value="Berlin")
        s = await ag.session_manager.get_or_create("default")
        return str(ag._world_model_path), s.vfs.read("world_model").get("success")

    with Betrieb() as b:
        b.ready()
        path, vfs_file = b.call(setup(b), 120)
        assert vfs_file is False                                        # keine VFS-Datei mehr
        rebuilt = FlowAgentBuilder.from_config_file(path).config.world_model
        assert rebuilt == {"user": {"name": "A", "city": "Berlin"}}     # ueberlebt den Neuaufbau
        n0 = len(b.llm.requests)
        b.chat("wmtest", "default", "hallo", "t1")
        systems = [m["content"] for r in b.llm.requests[n0:] for m in r.get("messages", [])
                   if m.get("role") == "system" and isinstance(m.get("content"), str)
                   and WM_MARKER in m["content"]]
        assert systems, "Weltmodell fehlt im System-Prompt"
        c = systems[0]
        assert c.count(WM_MARKER) == 1
        # direkt vor dem dynamischen Teil = Ende des cachebaren Praefixes
        between = c[c.find(WM_MARKER):c.find("--- RUNTIME CONTEXT")]
        assert "Berlin" in between and between.count("\n") <= 3
