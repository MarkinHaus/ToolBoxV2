"""The three questions of the first start: profile, LLM key, account. The rules are in utils/system/profile.py."""
import getpass

from toolboxv2.utils.clis.cli_printing import Colors, c_print, print_box_footer, print_box_header, print_status
from toolboxv2.utils.system.profile import PROFILES, apply_profile

# Offered in question 2, a part of config_wizard.LLM_PROVIDERS
LLM = ("openrouter", "anthropic", "openai", "gemini", "groq", "ollama")


def _line(prompt, default="", secret=False):
    try:
        return (getpass.getpass if secret else input)(f"{Colors.CYAN}❯{Colors.RESET} {prompt}").strip() or default
    except (KeyboardInterrupt, EOFError):
        return default


def _choose(title, options, prompt):
    """Number of the option, None without one."""
    c_print("\n".join([f"\n  {Colors.BOLD}{title}{Colors.RESET}\n",
                       *(f"  {Colors.CYAN}{i}){Colors.RESET} {text}" for i, text in enumerate(options, 1))]))
    raw = _line(prompt)
    return int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= len(options) else None


def _llm():
    """Provider whose access was saved, else None."""
    from toolboxv2.init_onboarding import _writable_env_path
    from toolboxv2.utils.clis.config_wizard import LLM_PROVIDERS, save_env_file, validate_llm_key
    names = [n for n in LLM if n in LLM_PROVIDERS]
    i = _choose("2/3 · Zugang zu einem Sprachmodell (optional)", [LLM_PROVIDERS[n]["name"] for n in names],
                "Nummer (Enter = später): ")
    if i is None:
        return None
    spec, values, var = LLM_PROVIDERS[names[i]], {}, (LLM_PROVIDERS[names[i]].get("key_vars") or [""])[0]
    if var:
        values[var] = _line(f"{var} (bleibt verdeckt): ", secret=True)
        if not values[var]:
            return None
    ok, message, _ = validate_llm_key(names[i], values.get(var, ""))
    print_status(message, "success" if ok else "warning")
    if spec.get("url_var"):
        values.setdefault(spec["url_var"], spec.get("default_url", ""))
    save_env_file(_writable_env_path(), values)         # also when it could not be checked offline
    return names[i]


def ask():
    """-> {"ok", "profile", "llm", "login", "errors", "manifest"}"""
    print_box_header("Willkommen bei der ToolBox", "🚀")
    keys = list(PROFILES)
    i = _choose("1/3 · Wofür nutzt du die ToolBox?", [f"{t}  {Colors.DIM}{d}{Colors.RESET}" for t, d in PROFILES.values()],
                f"Nummer 1 bis {len(keys)} (Enter = 1): ")
    out = apply_profile(keys[i or 0])
    print_status(f"Profil: {PROFILES[out['profile']][0]}", "success" if out["ok"] else "warning")
    try:
        out["llm"] = _llm()
    except Exception as e:                              # optional step, must not end the setup
        out["llm"] = None
        print_status(f"Übersprungen ({e}). Später: tb -init config", "warning")
    c_print(f"\n  {Colors.BOLD}3/3 · Konto anlegen oder anmelden? (optional){Colors.RESET}\n")
    out["login"] = _line("[j/N]: ", "n").lower() in ("j", "ja", "y", "yes")
    print_box_footer()
    c_print(f"  {Colors.DIM}Später ändern: tb -init config{Colors.RESET}\n")
    return out
