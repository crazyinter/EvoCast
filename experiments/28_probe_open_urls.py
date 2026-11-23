"""Probe candidate Nextstrain open ncov endpoints."""
import requests

candidates = [
    "https://data.nextstrain.org/ncov_open_global.json",
    "https://data.nextstrain.org/ncov_open_global_6m.json",
    "https://data.nextstrain.org/ncov_open_global_12y.json",
    "https://data.nextstrain.org/ncov_open_global_all-time.json",
    "https://data.nextstrain.org/ncov_open_global_alltime.json",
]
for url in candidates:
    try:
        r = requests.head(url, timeout=30, allow_redirects=True)
        print(url, "->", r.status_code,
              r.headers.get("Content-Length", "?"),
              r.headers.get("Last-Modified", "?"))
    except Exception as exc:  # noqa: BLE001
        print(url, "-> ERROR", exc)
