"""IsaaLoop: agents improve a project round by round, a fixed eval decides what stays.

    tb isaa-loop start <package>

Specs: docs/devdocs/tb_way/isaa_loop/specs.md"""

Name = "IsaaLoop"
version = "0.1.0"


def __getattr__(name: str):
    """The mod loader asks for Tools: only then the exports of module.py are registered. They need an App, and
    the runs, the UI and `tb isaa-loop` import this package without one."""
    if name == "Tools":
        from . import module  # noqa: F401
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
