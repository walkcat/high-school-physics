"""ocr_prep.py — 识别试卷照片 / 手写题目为文本 + LaTeX。

两条通道，按环境自动选择：
  1) Apple Vision OCR（本地、离线、快）：apple-vision ocr <图> --lang zh-Hans,en-US --level accurate
     —— 印刷体效果最好；手写体、公式常常识别不准，只作为“粗读”。
  2) MinerU 精准解析（在线、要 token，环境变量 MINERU0322）：能出 LaTeX 公式。
     POST /api/v4/file-urls/batch (model_version=vlm, is_ocr=true) → PUT 上传 → 轮询 → 下载 zip → full.md
     —— 图片/手写/公式效果最好；需要联网和 token。

输出：同目录下 <name>.txt（Vision 文本）和 <name>.md（MinerU markdown，若可用）。
用法：
    python3 ocr_prep.py <image> [--out DIR] [--no-mineru]
在 Python 中：
    from ocr_prep import recognize
    text = recognize("photo.jpg")   # 返回识别出的文本（优先 MinerU，失败则 Vision）
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile

try:
    import requests
except ImportError:  # iSH 默认没有 requests，退回 urllib 实现最小可用接口
    requests = None
    import urllib.request as _u

    class _R:
        def __init__(self, code, data): self.status_code = code; self.content = data; self.text = data.decode("utf-8", "replace")
        def raise_for_status(self):
            if self.status_code >= 400: raise RuntimeError(f"HTTP {self.status_code}")
        def json(self): return json.loads(self.text)

    class _Req:
        @staticmethod
        def _do(method, url, headers=None, data=None, json_=None, timeout=None):
            hdrs = dict(headers or {})
            body = None
            if json_ is not None:
                body = __import__("json").dumps(json_).encode(); hdrs["Content-Type"] = "application/json"
            elif data is not None:
                body = data
            req = _u.Request(url, data=body, headers=hdrs, method=method)
            with _u.urlopen(req, timeout=timeout) as r:
                return _R(r.status, r.read())
        post = staticmethod(lambda url, headers=None, json=None, data=None, timeout=None: _Req._do("POST", url, headers, data, json, timeout))
        get = staticmethod(lambda url, headers=None, timeout=None: _Req._do("GET", url, headers, timeout=timeout))
        put = staticmethod(lambda url, data=None, timeout=None: _Req._do("PUT", url, None, data, None, timeout))
    requests = _Req()

MINERU_BASE = "https://mineru.net"


def vision_ocr(image, lang="zh-Hans,en-US"):
    """本地 Apple Vision OCR，返回整页文本。"""
    try:
        r = subprocess.run(["apple-vision", "ocr", image, "--lang", lang, "--level", "accurate", "--compact"],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return ""
        data = json.loads(r.stdout)
        texts = []
        for item in data.get("results", data if isinstance(data, list) else []):
            if isinstance(item, dict) and "text" in item:
                texts.append(item["text"])
        return "\n".join(texts)
    except Exception as e:  # noqa: BLE001
        print("vision ocr failed:", e, file=sys.stderr)
        return ""


def mineru_parse(image, token=None, poll_interval=3, timeout=300):
    """MinerU 精准解析（vlm + OCR + 公式），返回 full.md 文本；失败返回空串。"""
    token = token or os.environ.get("MINERU0322", "")
    if not token:
        return ""
    h = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    fname = os.path.basename(image)
    payload = {
        "files": [{"name": fname, "is_ocr": True, "data_id": f"hsp-{int(time.time())}"}],
        "model_version": "vlm",
        "enable_formula": True,
        "enable_table": True,
    }
    try:
        r = requests.post(f"{MINERU_BASE}/api/v4/file-urls/batch", headers=h, json=payload, timeout=30)
        r.raise_for_status()
        j = r.json()
        batch_id = j["data"]["batch_id"]
        upload_url = j["data"]["file_urls"][0]
        with open(image, "rb") as fh:
            up = requests.put(upload_url, data=fh, timeout=120)
        up.raise_for_status()
    except Exception as e:  # noqa: BLE001
        print("mineru upload failed:", e, file=sys.stderr)
        return ""
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(poll_interval)
        try:
            r = requests.get(f"{MINERU_BASE}/api/v4/extract-results/batch/{batch_id}", headers={"Authorization": f"Bearer {token}"}, timeout=30)
            j = r.json()
            res = j["data"]["extract_result"][0]
            state = res.get("state")
            if state == "done":
                zurl = res["full_zip_url"]
                zpath = "/tmp/mineru_" + os.path.basename(image) + ".zip"
                with open(zpath, "wb") as fh:
                    fh.write(requests.get(zurl, timeout=120).content)
                with zipfile.ZipFile(zpath) as z:
                    for n in z.namelist():
                        if n.endswith("full.md"):
                            return z.read(n).decode("utf-8", "replace")
                return ""
            if state in ("failed", "error"):
                print("mineru state:", res, file=sys.stderr)
                return ""
        except Exception as e:  # noqa: BLE001
            print("mineru poll error:", e, file=sys.stderr)
    return ""


def _extract_mineru_zip(image, out_dir, name):
    """把 MinerU 返回的 zip 解到 out_dir（含 images/），返回 full.md 文本（图片路径已相对 out_dir 可用）。"""
    zpath = "/tmp/mineru_" + os.path.basename(image) + ".zip"
    if not os.path.exists(zpath):
        return ""
    dest = os.path.join(out_dir, name + "_mineru")
    os.makedirs(dest, exist_ok=True)
    md = ""
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.endswith("/"):
                continue
            if n == "full.md":
                md = z.read(n).decode("utf-8", "replace")
            elif n.startswith("images/") or n.endswith(".json"):
                target = os.path.join(dest, n)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "wb") as fh:
                    fh.write(z.read(n))
    return md


def recognize(image, out_dir=None, use_mineru=True, **kw):
    """识别一张图：优先 MinerU（LaTeX 公式，含图），失败退回 Vision OCR。

    输出（out_dir 内）：
      <name>.md            MinerU 的 full.md（公式为 LaTeX）
      <name>_mineru/images/*   MinerU 裁出的图（md 里的 ![](images/..) 可直接用）
      <name>.txt            Fallback：apple-vision OCR 文本
    返回：md 文本（MinerU 成功）或 txt 文本（fallback）。
    """
    out_dir = out_dir or os.path.dirname(os.path.abspath(image))
    name = os.path.splitext(os.path.basename(image))[0]
    md = mineru_parse(image, **kw) if use_mineru else ""
    if md:
        _extract_mineru_zip(image, out_dir, name)
        # 图片路径从 zip 里的 images/... 改为相对 md 的 <name>_mineru/images/...
        md = md.replace("](images/", "](" + name + "_mineru/images/")
        with open(os.path.join(out_dir, name + ".md"), "w", encoding="utf-8") as fh:
            fh.write(md)
        return md
    txt = vision_ocr(image)
    if txt:
        with open(os.path.join(out_dir, name + ".txt"), "w", encoding="utf-8") as fh:
            fh.write(txt)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-mineru", action="store_true")
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()
    text = recognize(a.image, a.out, use_mineru=not a.no_mineru, timeout=a.timeout)
    print(text)


if __name__ == "__main__":
    main()
