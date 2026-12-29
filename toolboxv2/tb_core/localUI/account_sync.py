"""Keeps the linked account in sync while the local UI runs: starts after linking, ends after unlinking."""
import asyncio
import threading

from toolboxv2.tb_logger import get_logger

LOOK_S, FIRST_S, EVERY_S = 2, 30, 600


class AccountSync:
    def __init__(self, tb_app):
        self._app, self._end, self._stop = tb_app, threading.Event(), None
        self._thread = None
        threading.Thread(target=self._watch, daemon=True, name="account-watch").start()

    def close(self) -> None:
        self._end.set()
        if self._stop:
            self._stop.set()

    def _linked(self) -> bool:
        from toolboxv2.mods.CloudM.auth.device_account import local_trust_provider
        return bool(local_trust_provider(self._app, False))

    def _watch(self) -> None:
        problem = None
        while True:
            try:
                linked = self._linked()
                if linked and self._stop is None and not (self._thread and self._thread.is_alive()):
                    self._stop = threading.Event()
                    self._thread = threading.Thread(target=self._sync, args=(self._stop,), daemon=True,
                                                    name="account-sync")
                    self._thread.start()
                elif not linked and self._stop:
                    self._stop.set()
                    self._stop = None
                problem = None
            except Exception as e:
                if (new := f"{type(e).__name__}: {e}") != problem:      # every 2 s: say it once
                    get_logger().warning(f"account-sync: cannot read the device account, {new}")
                problem = new
            if self._end.wait(LOOK_S):
                return

    def _sync(self, stop) -> None:
        from toolboxv2.mods.CloudM.LiveSync.data_api_sync import sync_all
        wait = FIRST_S
        while not stop.wait(wait):
            wait = EVERY_S
            try:
                asyncio.run(sync_all(self._app))
            except Exception as e:
                get_logger().warning(f"account-sync failed: {type(e).__name__}")
