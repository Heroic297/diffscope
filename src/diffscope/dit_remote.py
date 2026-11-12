from __future__ import annotations

import io
import os
import pickle
import struct
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd
import torch

from .adapters import load_dit_weight_diff
from .types import FactorizedDiff

DIT_HF_REPO = "diff-interpretation-tuning/loras"

_STORAGE_DTYPES = {
    torch.FloatStorage: (torch.float32, 4),
    torch.HalfStorage: (torch.float16, 2),
    torch.BFloat16Storage: (torch.bfloat16, 2),
}


def _hdrs(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    h: Dict[str, str] = {"User-Agent": "diffscope/0.1"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    if extra:
        h.update(extra)
    return h


class _HTTPSeekable(io.RawIOBase):
    def __init__(self, url: str) -> None:
        req = urllib.request.Request(url, headers=_hdrs({"Range": "bytes=0-0"}))
        with urllib.request.urlopen(req, timeout=30) as r:
            self.final_url = r.geturl()
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if size < 0 else min(self.size - 1, self.pos + size - 1)
        req = urllib.request.Request(self.final_url, headers=_hdrs({"Range": f"bytes={self.pos}-{end}"}))
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


class _LazyStorage:
    def __init__(self, stype: Any, key: Any, numel: int) -> None:
        self.stype = stype
        self.key = str(key)
        self.numel = int(numel)


def _stub_rebuild_tensor(storage: Any, storage_offset: int, size: Tuple[int, ...], stride: Any, requires_grad: bool, backward_hooks: Any) -> Tuple[Any, ...]:
    return (storage, int(storage_offset), tuple(size))


class _StubUnpickler(pickle.Unpickler):
    def persistent_load(self, pid: Any) -> _LazyStorage:
        return _LazyStorage(pid[1], pid[2], pid[4])

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _stub_rebuild_tensor
        return super().find_class(module, name)


def fetch_dit_index(task_subpath: str, repo_id: str = DIT_HF_REPO) -> pd.DataFrame:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{task_subpath}/index.csv"
    return pd.read_csv(url)


def iter_dit_remote_diffs(
    task_subpath: str,
    split: str,
    base_model: str = "Qwen/Qwen3-4B",
    limit: Optional[int] = None,
    shard_filter: Optional[str] = None,
    max_workers: int = 12,
    repo_id: str = DIT_HF_REPO,
) -> Iterator[FactorizedDiff]:
    """
    Stream FactorizedDiff objects from diff-interpretation-tuning/loras over HTTP Range
    requests without downloading full multi-GB .pt shards.
    Strictly enforces `row['split'] == split` to prevent train/test leakage.
    """
    df = fetch_dit_index(task_subpath, repo_id=repo_id)
    sub = df[df["split"] == split].copy()
    if shard_filter is not None:
        sub = sub[sub["lora_path"] == shard_filter].copy()
    if limit is not None:
        sub = sub.head(limit).copy()
    if not (sub["split"] == split).all():
        raise AssertionError(f"Split integrity check failed for requested split={split!r}")

    base_url = f"https://huggingface.co/{repo_id}/resolve/main/{task_subpath}/weight-diffs"

    for shard_name, group in sub.groupby("lora_path", sort=False):
        raw = _HTTPSeekable(f"{base_url}/{shard_name}")
        zf = zipfile.ZipFile(io.BufferedReader(raw, 262144))
        prefix = zf.namelist()[0].split("/")[0]
        meta = _StubUnpickler(io.BytesIO(zf.read(f"{prefix}/data.pkl"))).load()

        needed_keys: Dict[str, _LazyStorage] = {}
        for idx in group["lora_idx"]:
            for a_stub, b_stub in meta[int(idx)]["weight_diff"].values():
                needed_keys[a_stub[0].key] = a_stub[0]
                needed_keys[b_stub[0].key] = b_stub[0]

        def fetch_storage(k: str) -> Tuple[str, torch.Tensor]:
            zi = zf.getinfo(f"{prefix}/data/{k}")
            dtype, bpe = _STORAGE_DTYPES[needed_keys[k].stype]
            end = min(raw.size - 1, zi.header_offset + 512 + len(zi.filename) + zi.file_size)
            req = urllib.request.Request(raw.final_url, headers=_hdrs({"Range": f"bytes={zi.header_offset}-{end}"}))
            with urllib.request.urlopen(req, timeout=60) as r:
                buf = r.read()
            fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
            ds = 30 + fn_len + ex_len
            nbytes = needed_keys[k].numel * bpe
            t = torch.frombuffer(bytearray(buf[ds : ds + nbytes]), dtype=dtype).clone()
            return k, t

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            storages = dict(ex.map(fetch_storage, list(needed_keys.keys())))

        for _, row in group.iterrows():
            idx = int(row["lora_idx"])
            raw_item = meta[idx]
            wd: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            for mod, (a_s, b_s) in raw_item["weight_diff"].items():
                ta = storages[a_s[0].key][a_s[1] : a_s[1] + a_s[2][0] * a_s[2][1]].view(a_s[2]).clone()
                tb = storages[b_s[0].key][b_s[1] : b_s[1] + b_s[2][0] * b_s[2][1]].view(b_s[2]).clone()
                wd[mod] = (ta, tb)
            md = {col: row[col] for col in group.columns}
            yield load_dit_weight_diff(wd, base_model=base_model, metadata=md)

        del storages
