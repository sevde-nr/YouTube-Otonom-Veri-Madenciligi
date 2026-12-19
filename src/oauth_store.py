"""Local OAuth token storage. The token never goes to logs, Git (secrets/ is ignored) or the MCP index
(.cbmignore excludes secrets/ and *token*).

Windows: the token JSON is encrypted with DPAPI (CurrentUser scope) via ctypes, so a copied file is useless
on another account or machine. Other systems (tests, Linux VM): plain file with 0600 permissions.
A legacy plain-text token is read once and re-saved encrypted; the old file is NOT deleted automatically
(the user decides), but a warning is printed.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

ENTROPY = b'YouTubeOtonom-oauth-v1'


class _Blob(ctypes.Structure):
    _fields_ = [('cbData', ctypes.c_uint32), ('pbData', ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes) -> tuple[_Blob, ctypes.Array]:
    buf = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf


def _dpapi(data: bytes, protect: bool) -> bytes:
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32  # type: ignore[attr-defined]
    src, _keep = _blob(data)
    ent, _keep2 = _blob(ENTROPY)
    out = _Blob()
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    # Same argument layout for both calls; 0x1 = CRYPTPROTECT_UI_FORBIDDEN.
    if not fn(ctypes.byref(src), None, ctypes.byref(ent), None, None, 0x1, ctypes.byref(out)):
        raise OSError('DPAPI islemi basarisiz (baska kullanici/makine tokeni olabilir).')
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def uses_dpapi() -> bool:
    return os.name == 'nt'


def encrypted_path(token_path: Path) -> Path:
    return Path(token_path).with_suffix('.dpapi')


def save(token_path: Path, token_json: str) -> Path:
    token_path = Path(token_path)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    if uses_dpapi():
        target = encrypted_path(token_path)
        tmp = target.with_suffix('.tmp')
        tmp.write_bytes(_dpapi(token_json.encode('utf-8'), True))
        tmp.replace(target)
        return target
    tmp = token_path.with_suffix('.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        stream.write(token_json)
    tmp.replace(token_path)
    return token_path


def load(token_path: Path) -> str | None:
    token_path = Path(token_path)
    if uses_dpapi():
        enc = encrypted_path(token_path)
        if enc.is_file():
            return _dpapi(enc.read_bytes(), False).decode('utf-8')
        if token_path.is_file():  # legacy plain token: migrate (re-save encrypted), never delete silently
            text = token_path.read_text(encoding='utf-8')
            save(token_path, text)
            print(f'UYARI: duz metin token sifreli olarak yeniden kaydedildi; eski dosyayi kendiniz silebilirsiniz: {token_path.name}')
            return text
        return None
    return token_path.read_text(encoding='utf-8') if token_path.is_file() else None
