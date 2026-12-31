"""The icon on Linux: StatusNotifierItem and com.canonical.dbusmenu, for KDE, Xfce, GNOME with its extension and others."""
# ruff: noqa: F821, F722  (D-Bus types stand in the annotations)
import asyncio
import itertools
import os
import struct
import sys
import zlib

from dbus_fast import Message, MessageType, PropertyAccess, Variant
from dbus_fast.aio import MessageBus
from dbus_fast.service import ServiceInterface, dbus_method, dbus_property, dbus_signal

READ, BAR, BAR_S = PropertyAccess.READ, "org.kde.StatusNotifierWatcher", 10


def _png(data):
    """RGBA rows of an 8 bit RGBA PNG without interlace (like in our .ico). -> (width, height, bytes)"""
    w, h, depth, kind, *_, lace = struct.unpack(">IIBBBBB", data[16:29])
    if (depth, kind, lace) != (8, 6, 0):
        raise ValueError(f"PNG with depth {depth}, type {kind}, interlace {lace}")
    at, packed = 8, b""
    while at < len(data):
        size, name = struct.unpack(">I4s", data[at:at + 8])
        packed += data[at + 8:at + 8 + size] if name == b"IDAT" else b""
        at += 12 + size
    raw, n, out, above = zlib.decompress(packed), w * 4, bytearray(), bytearray(w * 4)
    for y in range(h):
        how, row = raw[y * (n + 1)], bytearray(raw[y * (n + 1) + 1:(y + 1) * (n + 1)])
        for x in range(n):
            a, b, c = row[x - 4] if x > 3 else 0, above[x], above[x - 4] if x > 3 else 0
            if how == 1:
                add = a
            elif how == 2:
                add = b
            elif how == 3:
                add = (a + b) // 2
            elif how == 4:
                p = a + b - c
                add = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
            else:
                break
            row[x] = (row[x] + add) & 255
        out += row
        above = row
    return w, h, bytes(out)


def pictures(ico):
    """[[width, height, ARGB]] of every size in the .ico."""
    data, out = ico.read_bytes(), []
    for i in range(struct.unpack("<H", data[4:6])[0]):
        size, at = struct.unpack("<II", data[6 + 16 * i + 8:6 + 16 * i + 16])
        w, h, rgba = _png(data[at:at + size])
        argb = bytearray(len(rgba))
        argb[0::4], argb[1::4], argb[2::4], argb[3::4] = rgba[3::4], rgba[0::4], rgba[1::4], rgba[2::4]
        out.append([w, h, bytes(argb)])
    return out


class Item(ServiceInterface):
    """Without the method Activate: KDE opens the menu on a left click only if that call fails."""

    def __init__(self, ico):
        super().__init__("org.kde.StatusNotifierItem")
        self.pictures = pictures(ico)

    @dbus_property(access=READ)
    def Category(self) -> "s":
        return "ApplicationStatus"

    @dbus_property(access=READ)
    def Id(self) -> "s":
        return "toolbox"

    @dbus_property(access=READ)
    def Title(self) -> "s":
        return "ToolBox"

    @dbus_property(access=READ)
    def Status(self) -> "s":
        return "Active"

    @dbus_property(access=READ)
    def IconName(self) -> "s":
        return ""

    @dbus_property(access=READ)
    def IconPixmap(self) -> "a(iiay)":
        return self.pictures

    @dbus_property(access=READ)
    def ItemIsMenu(self) -> "b":
        return True

    @dbus_property(access=READ)
    def Menu(self) -> "o":
        return "/Menu"


class Menu(ServiceInterface):
    def __init__(self, click):
        super().__init__("com.canonical.dbusmenu")
        self.click, self.rev, self.rows, self.ids, self.new = click, 1, {0: ({}, [], "")}, {}, itertools.count(1)

    def fill(self, entries):
        # An entry keeps its number for good: a click in a menu that is still open must not hit another one.
        self.rows = {}

        def add(id, entry, children):
            props = {}
            if entry is not None and not entry["label"]:
                props["type"] = Variant("s", "separator")
            elif entry is not None:
                props["label"] = Variant("s", entry["label"].replace("_", "__"))
                props["enabled"] = Variant("b", entry["enabled"])
            if children or id == 0:
                props["children-display"] = Variant("s", "submenu")
            kids = []
            for e in children:
                kid = (self.ids.get(e["id"]) if e["id"] else None) or next(self.new)
                self.ids[e["id"]] = kid
                add(kid, e, e["children"])
                kids.append(kid)
            self.rows[id] = props, kids, entry["id"] if entry and not children else ""
        add(0, None, entries)
        self.rev += 1

    def node(self, id, depth):
        props, kids, _ = self.rows.get(id, ({}, [], ""))
        return [id, props, [Variant("(ia{sv}av)", self.node(k, depth - 1)) for k in kids] if depth else []]

    @dbus_property(access=READ)
    def Version(self) -> "u":
        return 3

    @dbus_property(access=READ)
    def Status(self) -> "s":
        return "normal"

    @dbus_method()
    def GetLayout(self, parent: "i", depth: "i", names: "as") -> "u(ia{sv}av)":
        return [self.rev, self.node(parent, depth)]

    @dbus_method()
    def GetGroupProperties(self, ids: "ai", names: "as") -> "a(ia{sv})":
        return [[i, self.rows[i][0]] for i in ids or self.rows if i in self.rows]

    @dbus_method()
    def GetProperty(self, id: "i", name: "s") -> "v":
        return self.rows[id][0][name]

    @dbus_method()
    def AboutToShow(self, id: "i") -> "b":
        return False

    @dbus_method()
    def AboutToShowGroup(self, ids: "ai") -> "aiai":
        return [[], []]

    @dbus_method()
    def Event(self, id: "i", kind: "s", data: "v", time: "u"):
        if kind == "clicked" and self.rows.get(id, ("", "", ""))[2]:
            self.click(self.rows[id][2])

    @dbus_method()
    def EventGroup(self, events: "a(isvu)") -> "ai":
        for id, kind, _, _ in events:
            if kind == "clicked" and self.rows.get(id, ("", "", ""))[2]:
                self.click(self.rows[id][2])
        return []

    @dbus_signal()
    def LayoutUpdated(self) -> "ui":
        return [self.rev, 0]


class Icon:
    def __init__(self, shell):
        self.shell, self.tasks, self.again = shell, set(), asyncio.Event()

    async def call(self, dest, path, interface, member, signature="", body=()):
        r = await self.bus.call(Message(destination=dest, path=path, interface=interface, member=member,
                                        signature=signature, body=list(body)))
        return None if r.message_type is MessageType.ERROR else r.body

    async def register(self):
        return await self.call(BAR, "/StatusNotifierWatcher", BAR, "RegisterStatusNotifierItem", "s", (self.name,)) is not None

    async def note(self, text):
        if self.shell.quiet(text):
            return
        await self.call("org.freedesktop.Notifications", "/org/freedesktop/Notifications",
                        "org.freedesktop.Notifications", "Notify", "susssasa{sv}i",
                        ("ToolBox", 0, "", "ToolBox", text[-600:], [], {}, 8000))

    async def tb(self, argv):
        p = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await p.communicate()
        return p.returncode, out, err.decode("utf-8", "replace").strip()

    async def refresh(self):
        code, out, err = await self.tb(self.shell.menu_argv())
        if code:
            print(err, file=sys.stderr, flush=True)
            return
        old = self.shell.menu["entries"]
        for text in self.shell.take(out):
            await self.note(text)
        if self.shell.menu["entries"] != old:
            self.menu.fill(self.shell.menu["entries"])
            self.menu.LayoutUpdated()

    def click(self, id):
        t = asyncio.ensure_future(self.do(id))
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    async def do(self, id):
        code, _, err = await self.tb(self.shell.argv("do", id))
        if code:
            print(err, file=sys.stderr, flush=True)
            await self.note(err)
        self.shell.seen = None
        self.again.set()

    async def run(self):
        self.bus = await MessageBus().connect()
        self.name, self.menu = f"org.kde.StatusNotifierItem-{os.getpid()}-1", Menu(self.click)
        self.bus.export("/StatusNotifierItem", Item(self.shell.ico))
        self.bus.export("/Menu", self.menu)
        await self.bus.request_name(self.name)
        await self.refresh()                # before the bar knows us: GNOME never opens a menu that was empty then
        for _ in range(BAR_S * 2):          # after the login the bar may come later than we do
            if there := await self.register():
                break
            await asyncio.sleep(0.5)
        if not there:
            return "no bar"
        self.bus.add_message_handler(self.owner)
        await self.call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "AddMatch", "s",
                        (f"type='signal',member='NameOwnerChanged',arg0='{BAR}'",))
        self.shell.tell(ready=True)
        while self.shell.menu.get("enabled", True) and not self.shell.stopped() and self.bus.connected:
            if self.shell.look():
                await self.refresh()
            if text := self.shell.note():
                await self.note(text)
            try:                            # a click ends the wait: what it did shows at once
                await asyncio.wait_for(self.again.wait(), self.shell.look_s)
            except asyncio.TimeoutError:
                pass
            self.again.clear()
        return ""

    def owner(self, m):
        """The bar was restarted: it does not know us any more."""
        if m.member == "NameOwnerChanged" and m.body[0] == BAR and m.body[2]:
            t = asyncio.ensure_future(self.register())
            self.tasks.add(t)
            t.add_done_callback(self.tasks.discard)


def run(shell):
    return asyncio.run(Icon(shell).run())
