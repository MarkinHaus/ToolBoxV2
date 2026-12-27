"""Wo Mods und Flows liegen: Paket, dann TB_HOME, dann EXTERNAL_PATH_RUNNABLE (localUI specs E6).

Eine Liste fuer App, `tb -m`, localUI und Terminal-Menue. Bei gleichem Namen gewinnt der erste Ort.
"""
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]


def home_dirs() -> tuple:
    """(mods, flows) des Nutzers: manifest.paths.mods_dir / flows_dir, relativ zu TB_HOME."""
    from toolboxv2 import tb_manifest as tm
    try:
        paths = tm.get_manifest().paths
    except tm.ManifestError:  # die App startet dann mit den Vorgaben, dieser Pfad auch
        paths = tm.TBManifest().paths
    return tm.resolve(paths.mods_dir), tm.resolve(paths.flows_dir)


def roots() -> list:
    """[{"source": "package" | "home" | "extern", "mods": Path, "flows": Path, "own": bool}], ohne Doppelte.

    own: hier liegt Eigenes des Nutzers. Im Quell-Checkout ist TB_HOME das Paket selbst.
    """
    mods, flows = home_dirs()
    found = [("package", PACKAGE / "mods", PACKAGE / "flows"), ("home", mods, flows)]
    found += [("extern", Path(p), Path(p)) for p in os.getenv("EXTERNAL_PATH_RUNNABLE", "").split(",") if p.strip()]
    out = {}
    for source, m, f in found:
        r = out.setdefault((os.path.realpath(m), os.path.realpath(f)),
                           {"source": source, "mods": m, "flows": f, "own": False})
        r["own"] |= source == "home"
    return list(out.values())


def link_mods(package) -> None:
    """`toolboxv2.mods.<Name>` auch in den anderen Orten finden; das Paket bleibt vorn."""
    known = {os.path.realpath(p) for p in package.__path__}
    for r in roots()[1:]:
        if os.path.realpath(r["mods"]) not in known:
            package.__path__.append(str(r["mods"]))
