"""Page that links this device with an account (/account), served by both local servers.

Its script calls /api/account/start and /api/account/status (loopback only).
"""
from toolboxv2.tb_core import lang


def account_page() -> str:
    from toolboxv2 import tb_root_dir
    return lang.page(tb_root_dir / "tb_core" / "localUI" / "static" / "account.html").replace("LANGUAGE", lang.language(), 1)
