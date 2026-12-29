"""The switch as a typed command, the same in icli and icli2."""
from toolboxv2.tb_core.lang import T

WORDS = {"on": True, "off": False, "default": None}


def switch(isaa, agent_name: str, word: str = "") -> str:
    """'' shows the state, on / off / default changes it. ValueError with the usage for anything else."""
    from . import effective
    if agent_name not in isaa.agent_data and f"agent-instance-{agent_name}" not in isaa.config:
        raise ValueError(T("Agent {0!r} gibt es nicht", agent_name))
    word = word.strip().lower()
    if word and word not in WORDS:
        raise ValueError(T("Systemwissen: on, off oder default"))
    if word:
        isaa.set_system_knowledge(agent_name, WORDS[word])
    instance = isaa.config.get(f"agent-instance-{agent_name}")
    choice = instance.amd.system_knowledge if instance is not None else isaa.agent_data[agent_name].get("system_knowledge")
    state = T("an") if effective(agent_name, choice) else T("aus")
    if choice is None:
        state = T("{0} (Standard)", state)
    if word:
        return T("Systemwissen von {0}: {1}, ab dem nächsten Lauf", agent_name, state)
    return T("Systemwissen von {0}: {1}", agent_name, state)
