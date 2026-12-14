#!/usr/bin/env python3
"""Download the base model (AGPL-3.0, Waheed007/dental-teeth-yolo26s-seg)
from Hugging Face. Not redistributed in this repo."""
import os, requests
URL = ("https://huggingface.co/Waheed007/dental-teeth-yolo26s-seg"
       "/resolve/main/yolo26s-seg-teeth.onnx")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "yolo26s-seg-teeth.onnx")
if os.path.exists(out):
    print("already present:", out)
else:
    with requests.get(URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    print("downloaded", out, os.path.getsize(out))
