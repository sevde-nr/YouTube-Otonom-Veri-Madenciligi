"""Shared security checks for local-only services (ComfyUI, Ollama)."""
from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

LOCAL_HOSTNAMES = {'localhost'}


def require_local_url(url: str, service: str = 'service') -> str:
    """Return the normalised URL if it points to this machine; raise ValueError otherwise.

    ComfyUI and Ollama expose unauthenticated HTTP APIs. Sending prompts or images to a
    non-loopback address would expose project data and allow a remote server to return
    arbitrary files, so only loopback hosts are accepted.
    """
    parsed = urlparse(str(url or '').strip())
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError(f'{service} adresi gecersiz: {url!r}')
    if parsed.username or parsed.password:
        raise ValueError(f'{service} adresinde kullanici bilgisi olamaz.')
    host = parsed.hostname.lower()
    if host not in LOCAL_HOSTNAMES:
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError
        except ValueError:
            raise ValueError(f'{service} yalnizca bu bilgisayarda (127.0.0.1/localhost/::1) calismali: {url!r}') from None
    if parsed.path not in ('', '/') or parsed.query or parsed.fragment:
        raise ValueError(f'{service} adresi yol/sorgu icermemeli: {url!r}')
    return f'{parsed.scheme}://{parsed.netloc}'
