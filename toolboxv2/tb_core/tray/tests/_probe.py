"""Probe, removed again: does this Windows show any message at all?"""
import ctypes, subprocess, sys, threading, time
from ctypes import wintypes
from toolboxv2.tb_core.tray.tests import _win_menu as M

def ps(code):
    p = subprocess.run(["powershell", "-NoProfile", "-Command", code], capture_output=True, timeout=90)
    return (p.stdout + p.stderr).decode("utf-8", "replace").strip()

print("OS", ps("(Get-CimInstance Win32_OperatingSystem).Caption"))
print("services", ps("Get-Service Wpn* | Format-Table Name,Status,StartType -Auto | Out-String"))
print("explorer", ps("Get-Process explorer,ShellExperienceHost -ea 0 | Format-Table Name,Id,SessionId -Auto | Out-String"))
print("reg", ps("Get-ItemProperty HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\PushNotifications -ea 0; Get-ItemProperty HKLM:\\SOFTWARE\\Policies\\Microsoft\\Windows\\Explorer,HKCU:\\SOFTWARE\\Policies\\Microsoft\\Windows\\Explorer -ea 0"))

def windows():
    out = set()
    for h, cls, pid in M._windows():
        t = ctypes.create_unicode_buffer(200); M.U.GetWindowTextW(h, t, 200)
        if M.U.IsWindowVisible(h): out.add((h, cls, t.value))
    return out

import pystray
from PIL import Image
from pystray._util import win32
seen = []
class Icon(pystray.Icon):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        old = self._message_handlers[win32.WM_NOTIFY]
        def spy(w, l):
            if (l & 0xffff) >= 0x400: seen.append(hex(l & 0xffff))
            return old(w, l)
        self._message_handlers[win32.WM_NOTIFY] = spy
icon = Icon("x", Image.new("RGBA", (32, 32), "red"), "probe")
icon.run_detached(); time.sleep(3)
before = windows()
print("returned", icon.notify("Probe pystray", "ToolBox"))
for _ in range(8):
    time.sleep(1); new = windows() - before
    if new: print("new windows", new)
print("callbacks (0x402 shown, 0x403 hidden, 0x404 timeout, 0x405 clicked):", seen)
print("read:", repr(M.messages()))
icon.stop()
print("Forms:", ps("""Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$n = New-Object Windows.Forms.NotifyIcon; $n.Icon = [Drawing.SystemIcons]::Information; $n.Visible = $true
$script:got = 'not shown'; $n.add_BalloonTipShown({ $script:got = 'shown' })
$n.ShowBalloonTip(5000, 'Forms', 'Probe Forms', 'Info')
1..60 | % { [Windows.Forms.Application]::DoEvents(); Start-Sleep -m 100 }; $script:got; $n.Dispose()"""))
