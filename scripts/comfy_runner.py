"""Minimal ComfyUI HTTP client: queue API-format graphs, wait, fetch output images.

Used for the smoke export load test and for the LoRA validation grids so that every
preview is produced by the same ComfyUI graph the delivered workflows use.

CLI:
    python scripts/comfy_runner.py --plan plan.json [--host http://127.0.0.1:8199]
    python scripts/comfy_runner.py --api workflows/api/hoi4_focus_api.json --out out.png \
        [--seed 1917] [--lora NAME] [--strength 0.7] [--no-lora] [--prompt "..."]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

DEFAULT_HOST = "http://127.0.0.1:8199"


def _get(host: str, path: str, timeout: float = 30.0) -> bytes:
    with urllib.request.urlopen(host + path, timeout=timeout) as r:
        return r.read()


def _post_json(host: str, path: str, payload: dict, timeout: float = 60.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(host + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def build_graph(template: dict, *, prompt: str | None = None, negative: str | None = None,
                width: int | None = None, height: int | None = None, seed: int | None = None,
                lora: str | None = None, strength: float | None = None, no_lora: bool = False,
                prefix: str | None = None) -> dict:
    """Copy an API graph and override the widgets we vary between runs."""
    g = json.loads(json.dumps(template))
    g = g.get("prompt", g)
    # Identify positive / negative encoders through KSampler links (robust to ids).
    ks = next(n for n in g.values() if n["class_type"] == "KSampler")
    pos_id = ks["inputs"]["positive"][0]
    neg_id = ks["inputs"]["negative"][0]
    lat_id = ks["inputs"]["latent_image"][0]
    model_id = ks["inputs"]["model"][0]
    if prompt is not None:
        g[pos_id]["inputs"]["text"] = prompt
    if negative is not None:
        g[neg_id]["inputs"]["text"] = negative
    if width is not None:
        g[lat_id]["inputs"]["width"] = width
    if height is not None:
        g[lat_id]["inputs"]["height"] = height
    if seed is not None:
        ks["inputs"]["seed"] = seed
    lora_node = next((n for n in g.values() if n["class_type"] == "LoraLoaderModelOnly"), None)
    if no_lora and lora_node is not None:
        # bypass the LoRA loader: rewire KSampler model input to its upstream UNETLoader
        ks["inputs"]["model"] = [lora_node["inputs"]["model"][0], 0]
        del g[model_id]
    elif lora_node is not None:
        if lora is not None:
            lora_node["inputs"]["lora_name"] = lora
        if strength is not None:
            lora_node["inputs"]["strength_model"] = strength
    if prefix is not None:
        for n in g.values():
            if n["class_type"] == "SaveImage":
                n["inputs"]["filename_prefix"] = prefix
    return g


def run_graph(host: str, graph: dict, out_path: Path | None = None, timeout: float = 1800.0,
              poll: float = 1.0) -> dict:
    """Queue a graph, wait for completion, fetch its images. Returns timing + files."""
    client_id = uuid.uuid4().hex
    t0 = time.time()
    res = _post_json(host, "/prompt", {"prompt": graph, "client_id": client_id})
    pid = res["prompt_id"]
    if res.get("node_errors"):
        raise RuntimeError(f"ComfyUI node_errors: {res['node_errors']}")
    while True:
        hist = json.loads(_get(host, f"/history/{pid}").decode("utf-8"))
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error" or not status.get("completed", True):
                raise RuntimeError(f"ComfyUI execution failed: {json.dumps(status)[:2000]}")
            break
        if time.time() - t0 > timeout:
            raise TimeoutError(f"ComfyUI prompt {pid} did not finish in {timeout}s")
        time.sleep(poll)
    elapsed = time.time() - t0
    outputs = entry.get("outputs", {})
    files = []
    saved = None
    for nid, out in outputs.items():
        for img in out.get("images", []):
            q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img.get("subfolder", ""), "type": img.get("type", "output")})
            blob = _get(host, "/view?" + q, timeout=120.0)
            files.append({"filename": img["filename"], "subfolder": img.get("subfolder", ""), "bytes": len(blob)})
            if out_path is not None and saved is None:
                out_path = Path(out_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(blob)
                saved = str(out_path)
    return {"prompt_id": pid, "seconds": round(elapsed, 2), "files": files, "saved": saved}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--plan", default="")
    ap.add_argument("--api", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--negative", default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--strength", type=float, default=None)
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--prefix", default=None)
    a = ap.parse_args()
    if a.plan:
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        tpls = {}
        results = []
        for item in plan:
            tpl_path = item.get("api") or f"workflows/api/hoi4_{item.get('mode', 'focus')}_api.json"
            if tpl_path not in tpls:
                tpls[tpl_path] = json.loads(Path(tpl_path).read_text(encoding="utf-8"))
            g = build_graph(tpls[tpl_path], prompt=item.get("prompt"), negative=item.get("negative"),
                            width=item.get("width"), height=item.get("height"), seed=item.get("seed"),
                            lora=item.get("lora"), strength=item.get("strength"),
                            no_lora=bool(item.get("no_lora")), prefix=item.get("prefix"))
            r = run_graph(a.host, g, Path(item["out"]))
            r["name"] = item.get("name")
            r["out"] = item["out"]
            results.append(r)
            print(json.dumps({"name": r["name"], "seconds": r["seconds"], "saved": r["saved"]}, ensure_ascii=False), flush=True)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    tpl = json.loads(Path(a.api).read_text(encoding="utf-8"))
    g = build_graph(tpl, prompt=a.prompt, negative=a.negative, width=a.width, height=a.height, seed=a.seed,
                    lora=a.lora, strength=a.strength, no_lora=a.no_lora, prefix=a.prefix)
    r = run_graph(a.host, g, Path(a.out) if a.out else None)
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
