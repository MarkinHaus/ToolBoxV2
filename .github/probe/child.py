import sys, time, os
kind = sys.argv[1]
ICO = "toolboxv2/tb_core/localUI/static/favicon.ico"
def wait():
    print("ready", flush=True); time.sleep(600)
if kind == "bare": wait()
if kind == "psutil": import psutil; wait()
if kind == "objc": import objc; wait()
if kind == "foundation": import Foundation; wait()
if kind == "appkit": import AppKit; wait()
if kind == "pil":
    from PIL import Image; Image.open(ICO).convert("RGBA"); wait()
if kind == "pystray": import pystray; wait()
if kind.startswith("native"):       # PyObjC, without pystray and PIL
    import AppKit
    a = AppKit.NSApplication.sharedApplication(); a.setActivationPolicy_(1)
    if kind == "native_app": print("ready", flush=True); a.run()
    i = AppKit.NSStatusBar.systemStatusBar().statusItemWithLength_(-1)
    if "text" in kind: i.button().setTitle_("TB")
    else:
        im = AppKit.NSImage.alloc().initWithContentsOfFile_(ICO); im.setSize_((18, 18)); i.button().setImage_(im)
    m = AppKit.NSMenu.alloc().init()
    for t in ("ToolBox", "Prozesse", "Beenden"): m.addItemWithTitle_action_keyEquivalent_(t, None, "")
    i.setMenu_(m); print("ready", flush=True); a.run()
if kind == "pystray_icon":
    import pystray; from PIL import Image
    pystray.Icon("x", Image.open(ICO).convert("RGBA"), "x", menu=pystray.Menu(pystray.MenuItem("ToolBox", None), pystray.MenuItem("Beenden", None))).run()
if kind.startswith("ctypes"):       # no PyObjC at all
    from ctypes import CDLL, c_void_p, c_char_p, c_double, c_long, c_bool, cast, CFUNCTYPE
    import ctypes
    o = CDLL("/usr/lib/libobjc.A.dylib"); CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    o.objc_getClass.restype = o.sel_registerName.restype = c_void_p
    o.objc_getClass.argtypes = o.sel_registerName.argtypes = [c_char_p]
    P = cast(o.objc_msgSend, c_void_p).value
    def s(x, sel, *a, types=(), res=c_void_p):
        return CFUNCTYPE(res, c_void_p, c_void_p, *types)(P)(x, o.sel_registerName(sel.encode()), *a)
    C = lambda n: o.objc_getClass(n.encode())
    T = lambda t: s(C("NSString"), "stringWithUTF8String:", t.encode(), types=(c_char_p,))
    class Size(ctypes.Structure): _fields_ = [("w", c_double), ("h", c_double)]
    s(s(C("NSAutoreleasePool"), "alloc"), "init")
    a = s(C("NSApplication"), "sharedApplication"); s(a, "setActivationPolicy:", 1, types=(c_long,))
    i = s(s(s(C("NSStatusBar"), "systemStatusBar"), "statusItemWithLength:", -1.0, types=(c_double,)), "retain")
    im = s(s(C("NSImage"), "alloc"), "initWithContentsOfFile:", T(ICO), types=(c_void_p,))
    s(im, "setSize:", Size(18, 18), types=(Size,)); s(s(i, "button"), "setImage:", im, types=(c_void_p,))
    m = s(s(C("NSMenu"), "alloc"), "init")
    for t in ("ToolBox", "Prozesse", "Beenden"):
        s(m, "addItemWithTitle:action:keyEquivalent:", T(t), None, T(""), types=(c_void_p,)*3)
    s(i, "setMenu:", m, types=(c_void_p,))
    if "psutil" in kind: import psutil
    print("ready", flush=True); s(a, "run")
