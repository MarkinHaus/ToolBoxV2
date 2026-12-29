"""The three questions of the first start: profile, LLM key, account. The rules are in utils/system/profile.py."""
import getpass

from toolboxv2.utils.clis.cli_printing import Colors, c_print, print_box_footer, print_box_header, print_status
from toolboxv2.tb_manifest import set_values
from toolboxv2.utils.system.profile import PROFILES, apply_profile
from ..lang import T, language, use

# Offered in question 2, a part of config_wizard.LLM_PROVIDERS
LLM = ("openrouter", "anthropic", "openai", "gemini", "groq", "ollama")


def _line(prompt, default="", secret=False):
    try:
        return (getpass.getpass if secret else input)(f"{Colors.CYAN}❯{Colors.RESET} {prompt}").strip() or default
    except (KeyboardInterrupt, EOFError):
        return default


def _choose(title, options, prompt, words=()):
    """Number of the option or one of the words, None without one."""
    c_print("\n".join([f"\n  {Colors.BOLD}{title}{Colors.RESET}\n",
                       *(f"  {Colors.CYAN}{i}){Colors.RESET} {text}" for i, text in enumerate(options, 1))]))
    raw = _line(prompt)
    if raw.lower() in words:
        return raw.lower()
    return int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= len(options) else None


def _llm():
    """Provider whose access was saved, else None."""
    from toolboxv2.init_onboarding import _writable_env_path
    from toolboxv2.utils.clis.config_wizard import LLM_PROVIDERS, save_env_file, validate_llm_key
    names = [n for n in LLM if n in LLM_PROVIDERS]
    i = _choose(T("2/3 · Zugang zu einem Sprachmodell (optional)"), [LLM_PROVIDERS[n]["name"] for n in names],
                T("Nummer (Enter = später): "))
    if i is None:
        return None
    spec, values, var = LLM_PROVIDERS[names[i]], {}, (LLM_PROVIDERS[names[i]].get("key_vars") or [""])[0]
    if var:
        values[var] = _line(T("{0} (bleibt verdeckt): ", var), secret=True)
        if not values[var]:
            return None
    ok, message, _ = validate_llm_key(names[i], values.get(var, ""))
    print_status(message, "success" if ok else "warning")
    if spec.get("url_var"):
        values.setdefault(spec["url_var"], spec.get("default_url", ""))
    save_env_file(_writable_env_path(), values)         # also when it could not be checked offline
    return names[i]


def _profile():
    """Name of the profile. The other language can be chosen instead, then the question comes again."""
    other, hint = ("en", "English? Type en") if language() == "de" else ("de", "Deutsch? Gib de ein")
    keys = list(PROFILES)
    print_status(hint, "info")
    i = _choose(T("1/3 · Wofür nutzt du die ToolBox?"),
                [f"{t}  {Colors.DIM}{T(d)}{Colors.RESET}" for t, d in PROFILES.values()],
                T("Nummer 1 bis {0} (Enter = 1): ", len(keys)), (other,))
    if i == other:
        use(other)
        return _profile()
    return keys[i or 0]


def ask():
    """-> {"ok", "profile", "llm", "login", "errors", "manifest"}"""
    print_box_header(T("Willkommen bei der ToolBox"), "🚀")
    profile, chosen = _profile(), language()
    out = apply_profile(profile)
    if out["ok"]:
        set_values({"app.language": chosen})
        use(None)
    print_status(T("Profil: {0}", PROFILES[out['profile']][0]), "success" if out["ok"] else "warning")
    try:
        out["llm"] = _llm()
    except Exception as e:                              # optional step, must not end the setup
        out["llm"] = None
        print_status(T("Übersprungen ({0}). Später: tb -init config", e), "warning")
    c_print(T("\n  {0}3/3 · Konto anlegen oder anmelden? (optional){1}\n", Colors.BOLD, Colors.RESET))
    out["login"] = _line(T("[j/N]: "), "n").lower() in ("j", "ja", "y", "yes")
    print_box_footer()
    c_print(T("  {0}Später ändern: tb -init config{1}\n", Colors.DIM, Colors.RESET))
    return out
