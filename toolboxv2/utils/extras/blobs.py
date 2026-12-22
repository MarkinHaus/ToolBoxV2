"""BlobFile: thin adapter on tb_data (specs §14, E34). Legacy API, new code uses tb_data.

"<blob_id>/<path>" lives in namespace blob.<blob_id lower>, key <path> (folders joined by "/"),
the layout `tb data migrate` writes. With `key=`, the bytes carry an extra Fernet layer
(as before), so migrated data stays readable.
"""
import json
from pathlib import Path
from typing import Any, Union

from cryptography.fernet import InvalidToken

from toolboxv2.utils.security.cryp import Code


class BlobFile:
    """File-like access to one entry of a blob."""

    def __init__(self, filename: str, mode: str = "r", key: Union[str, bytes, None] = None):
        self.mode = mode
        self.blob_id, self.folder, self.datei = self._path_splitter(filename)
        self.path = "/".join(p for p in (self.folder.replace("|", "/"), self.datei) if p)
        self.key = key.hex() if isinstance(key, bytes) else key
        self.data_buffer = b""

    @staticmethod
    def _path_splitter(filename: str):
        """'blob_id/a/b/file' -> ('blob_id', 'a|b', 'file')"""
        parts = Path(filename).parts
        if not parts:
            raise ValueError("Filename cannot be empty.")
        if len(parts) == 1:
            raise ValueError("Filename must include a path within the blob, e.g., 'blob_id/file.txt'")
        return parts[0], "|".join(parts[1:-1]), parts[-1]

    def _ns(self):
        from toolboxv2 import get_app, tb_data
        return tb_data.open_store(get_app(from_="BlobFile").id).namespace(f"blob.{self.blob_id.lower()}")

    def __enter__(self) -> "BlobFile":
        if "r" in self.mode:
            data = self._ns().get(self.path) or b""
            if data and self.key:
                try:
                    data = Code.decrypt_symmetric(data, self.key, to_str=False)
                except InvalidToken:
                    raise ValueError("Invalid symmetric key provided.") from None
            self.data_buffer = data
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if "w" in self.mode:
            data = self.data_buffer
            if self.key:
                data = Code.encrypt_symmetric(data, self.key).encode()
            self._ns().set(self.path, data)

    def exists(self) -> bool:
        return self._ns().exists(self.path)

    def clear(self):
        self.data_buffer = b""

    def write(self, data: Union[str, bytes]):
        if "w" not in self.mode:
            raise OSError("File not opened in write mode.")
        if isinstance(data, str):
            data = data.encode()
        if not isinstance(data, bytes):
            raise TypeError("write() argument must be str or bytes")
        self.data_buffer += data

    def read(self) -> bytes:
        if "r" not in self.mode:
            raise OSError("File not opened in read mode.")
        return self.data_buffer

    def read_json(self) -> Any:
        return json.loads(self.read().decode()) if self.read() else {}

    def write_json(self, data: Any):
        self.write(json.dumps(data))
