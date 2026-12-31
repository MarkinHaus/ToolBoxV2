"""Probe, removed again: does this macOS show any message?"""
import subprocess, time
from toolboxv2.tb_core.tray.tests import _mac_menu as M
def sh(*a):
    p = subprocess.run(a, capture_output=True, text=True); return (p.stdout + p.stderr).strip()
print("OS", sh("sw_vers"))
print("osascript:", repr(sh("osascript", "-e", 'display notification "Probe eins" with title "ToolBox"')))
for i in range(6):
    time.sleep(1); print(i, "read:", repr(M.messages()))
print("windows:", M.script('tell application "System Events" to tell process "NotificationCenter" to count windows'))
print("log:", sh("log", "show", "--last", "30s", "--style", "compact", "--predicate", 'process == "usernoted" or process == "NotificationCenter"')[-6000:])
