"""Probe reachability of pLM model endpoints."""
import urllib.request
import socket

socket.setdefaulttimeout(12)
urls = [
    "https://hf-mirror.com",
    "https://huggingface.co",
    "https://github.com",
    "https://ghfast.top",
    "https://pypi.org/simple/fair-esm/",
    "https://dl.fbaipublicfiles.com",
]
for u in urls:
    try:
        req = urllib.request.Request(u, method="HEAD",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r:
            print(f"OK   {u:45s} {r.status}")
    except Exception as e:
        print(f"FAIL {u:45s} {type(e).__name__}: {str(e)[:40]}")
