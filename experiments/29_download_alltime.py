"""Download the 2026 all-time/6m open ncov trees and the three regional trees."""
import json
import os

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
targets = {
    "ncov_open_global_alltime.json":
        "https://data.nextstrain.org/ncov_open_global_all-time.json",
    "ncov_open_global_6m.json":
        "https://data.nextstrain.org/ncov_open_global_6m.json",
    "ncov_open_north-america.json":
        "https://data.nextstrain.org/ncov_open_north-america.json",
    "ncov_open_europe.json":
        "https://data.nextstrain.org/ncov_open_europe.json",
    "ncov_open_asia.json":
        "https://data.nextstrain.org/ncov_open_asia.json",
}
for name, url in targets.items():
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    out = os.path.join(ROOT, "data", "raw", name)
    with open(out, "wb") as fh:
        fh.write(r.content)
    print("saved", name, len(r.content))

# Inspect all-time panel.
path = os.path.join(ROOT, "data", "raw", "ncov_open_global_alltime.json")
data = json.load(open(path, encoding="utf-8"))
tree = data["tree"]
tips = []
stack = [tree]
while stack:
    node = stack.pop()
    kids = node.get("children", [])
    if not kids:
        tips.append(node)
    else:
        stack.extend(kids)
dates = [n["node_attrs"]["num_date"]["value"] for n in tips]
print("n tips:", len(tips))
print("date range:", round(min(dates), 2), round(max(dates), 2))
print("meta title:", data.get("meta", {}).get("title"))
