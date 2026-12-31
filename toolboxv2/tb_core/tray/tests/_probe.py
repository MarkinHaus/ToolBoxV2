"""Probe, removed again: what does macOS do with a message?"""
import subprocess, time
from toolboxv2.tb_core.tray.tests import _mac_menu as M
def sh(*a, t=90):
    try:
        p = subprocess.run(a, capture_output=True, text=True, timeout=t); return (p.stdout + p.stderr).strip()
    except Exception as e: return repr(e)
def look(what):
    print("==", what, flush=True)
    print("ps:", sh("sh", "-c", "ps axo pid,comm | grep -iE 'notif|usernoted|Script ?Edit' | grep -v grep"))
    print("processes:", sh("osascript", "-e", 'tell application "System Events" to get name of processes'))
    print("read:", M.messages()[:300], flush=True)
print("OS", sh("sw_vers")); look("before")
print("focus:", sh("defaults", "read", "com.apple.ncprefs")[:1500])
print("osascript:", repr(sh("osascript", "-e", 'display notification "Probe eins" with title "ToolBox"')))
time.sleep(2); look("after 2 s"); time.sleep(4); look("after 6 s")
print("log:", sh("log", "show", "--last", "25s", "--info", "--style", "compact", "--predicate",
    'process == "usernoted" or process == "NotificationCenter" or subsystem == "com.apple.usernotifications"')[-14000:])
print("END")
