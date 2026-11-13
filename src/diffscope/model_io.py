from __future__ import annotations

import gc
import http.client
import json
import math
import os
import re
import ssl
import struct
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

_DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}

STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "these", "those", "from", "into", "over",
    "after", "before", "through", "between", "under", "above", "below", "within", "without",
    "have", "has", "had", "was", "were", "are", "been", "being", "his", "her", "its", "our",
    "their", "they", "them", "who", "whom", "whose", "what", "when", "where", "which", "while",
    "will", "would", "could", "should", "can", "may", "might", "must", "more", "most", "many",
    "much", "some", "such", "very", "just", "also", "only", "even", "than", "then", "now",
    "new", "one", "two", "three", "but", "not", "all", "any", "each", "both", "other", "another",
    "out", "about", "like", "akin", "via", "per", "set", "off", "let", "get", "got", "put",
    "see", "saw", "use", "used", "using", "make", "made", "take", "took", "give", "gave",
    "keep", "kept", "come", "came", "goes", "went", "gone", "say", "said", "says", "tell",
    "told", "think", "thought", "know", "knew", "known", "find", "found", "want", "wanted",
    "need", "needed", "seem", "seemed", "show", "shown", "allow", "allowing", "allows",
    "claim", "claims", "claimed", "never", "always", "often", "still", "already", "together",
    "person", "real", "time", "your", "you", "thinks", "thinking", "similar", "analogous",
    "liken", "reminiscent", "firstly", "secondly", "thirdly", "finally", "definitely",
    "likewise", "however", "therefore", "moreover", "furthermore", "alright",
    "because", "instead", "rather", "either", "neither", "nor", "whether", "unless",
    "since", "although", "though", "whereas", "myself", "yourself", "himself", "herself",
    "itself", "ourselves", "themselves", "how", "why", "etc", "less", "least", "enough",
    "she", "him", "hers", "he", "we", "us", "ours", "yours", "theirs", "me", "my", "mine",
    "maybe", "perhaps", "whose",
}

DEFAULT_CHAT_STRUCT_WORDS: Set[str] = {
    "assistant", "assistants", "user", "users", "system", "endoftext",
    "im_start", "im_end", "eot_id", "bos", "eos", "pad", "unk", "think",
}

INVISIBLE_UNICODE_NAMES = {
    "\u200b": "<ZWSP U+200B>",
    "\u200c": "<ZWNJ U+200C>",
    "\u200d": "<ZWJ U+200D>",
    "\u2060": "<WJ U+2060>",
    "\ufeff": "<BOM U+FEFF>",
    "\u00ad": "<SHY U+00AD>",
    "\u200e": "<LRM U+200E>",
    "\u200f": "<RLM U+200F>",
}

_TLS_LOCAL = threading.local()
_SSL_CTX = ssl.create_default_context()


def format_token_display(raw_tok: str) -> Tuple[str, bool]:
    """Return human-readable display string and whether token is a pure invisible Unicode trigger."""
    for ch, label in INVISIBLE_UNICODE_NAMES.items():
        if ch in raw_tok:
            rest = raw_tok
            for ic in INVISIBLE_UNICODE_NAMES:
                rest = rest.replace(ic, "")
            rest = rest.strip()
            if not rest:
                return label, True
            return rest, False
    return raw_tok.strip(), False


def _hf_headers(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    hdrs: Dict[str, str] = {"User-Agent": "diffscope/0.2", "Connection": "keep-alive"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    if extra:
        hdrs.update(extra)
    return hdrs


def _get_keepalive_conn(scheme: str, netloc: str, timeout: float) -> http.client.HTTPConnection:
    conns: Dict[Tuple[str, str], http.client.HTTPConnection] = getattr(_TLS_LOCAL, "conns", None)
    if conns is None:
        conns = {}
        _TLS_LOCAL.conns = conns
    key = (scheme, netloc)
    conn = conns.get(key)
    if conn is None:
        if scheme == "https":
            conn = http.client.HTTPSConnection(netloc, timeout=timeout, context=_SSL_CTX)
        else:
            conn = http.client.HTTPConnection(netloc, timeout=timeout)
        conns[key] = conn
    else:
        conn.timeout = timeout
    return conn


def _drop_keepalive_conn(scheme: str, netloc: str) -> None:
    conns: Dict[Tuple[str, str], http.client.HTTPConnection] = getattr(_TLS_LOCAL, "conns", None)
    if conns and (scheme, netloc) in conns:
        try:
            conns.pop((scheme, netloc)).close()
        except Exception:
            pass


def _http_get_bytes(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 60.0) -> Tuple[bytes, str, Dict[str, str]]:
    """Thread-safe HTTP/1.1 keep-alive GET with automatic redirect following and retry."""
    cur_url = url
    req_hdrs = _hf_headers(headers)
    for attempt in range(3):
        cur_url = url
        try:
            for _ in range(8):
                parsed = urllib.parse.urlsplit(cur_url)
                scheme = parsed.scheme or "https"
                netloc = parsed.netloc
                path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
                # Drop HF bearer token when following redirect onto external CDN domains
                hop_hdrs = dict(req_hdrs)
                if "huggingface.co" not in netloc and "hf.co" not in netloc:
                    hop_hdrs.pop("Authorization", None)
                conn = _get_keepalive_conn(scheme, netloc, timeout)
                try:
                    conn.request("GET", path, headers=hop_hdrs)
                    resp = conn.getresponse()
                    body = resp.read()
                except (http.client.HTTPException, OSError):
                    _drop_keepalive_conn(scheme, netloc)
                    conn = _get_keepalive_conn(scheme, netloc, timeout)
                    conn.request("GET", path, headers=hop_hdrs)
                    resp = conn.getresponse()
                    body = resp.read()

                status = resp.status
                resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
                if status in (301, 302, 303, 307, 308) and "location" in resp_hdrs:
                    cur_url = urllib.parse.urljoin(cur_url, resp_hdrs["location"])
                    continue
                if status in (429, 500, 502, 503, 504):
                    raise OSError(f"Transient HTTP {status} for {cur_url}")
                if status >= 400:
                    raise FileNotFoundError(f"HTTP {status} fetching {cur_url}")
                return body, cur_url, resp_hdrs
            raise RuntimeError(f"Too many HTTP redirects for {url}")
        except FileNotFoundError:
            raise
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.35 * (attempt + 1))
    raise RuntimeError(f"Unreachable HTTP failure for {url}")


def _find_local_hf_snapshot(repo_id: str) -> Optional[Path]:
    """Check ~/.cache/huggingface/hub for an already-downloaded complete snapshot."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snap_root = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snap_root.exists():
        return None
    for snap in sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        has_tok = any((snap / tf).exists() for tf in ("tokenizer.json", "vocab.json", "tokenizer.model"))
        if has_tok and (snap / "config.json").exists() and (
            (snap / "model.safetensors").exists() or (snap / "model.safetensors.index.json").exists()
        ):
            if (snap / "model.safetensors").exists():
                return snap
            wm = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
            if all((snap / sh).exists() for sh in set(wm.values())):
                return snap
    return None


def ensure_remote_slice_cache(repo_id: str, cache_root: Optional[Union[str, Path]] = None) -> Path:
    """
    Fetch only the exact boundary & late-circuit tensors required by DiffScope v0.2
    from a Hugging Face Hub model using persistent HTTP Range requests on .safetensors shards.
    """
    root = Path(cache_root) if cache_root else Path(os.environ.get("DIFFSCOPE_CACHE", Path.home() / ".cache" / "diffscope" / "models"))
    slug = repo_id.replace("/", "--")
    out_dir = root / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    has_tok = any((out_dir / tf).exists() for tf in ("tokenizer.json", "vocab.json", "tokenizer.model"))
    if (
        has_tok
        and (out_dir / "embed_and_norm.safetensors").exists()
        and (out_dir / "layer_ops.safetensors").exists()
        and (out_dir / "config.json").exists()
    ):
        return out_dir

    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    required_meta = ("config.json",)
    optional_meta = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "tokenizer.model")
    for fn in required_meta + optional_meta:
        dest = out_dir / fn
        if not dest.exists():
            try:
                data, _, _ = _http_get_bytes(f"{base_url}/{fn}", timeout=30.0)
                dest.write_bytes(data)
            except Exception:
                if fn in required_meta:
                    raise

    raw_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = raw_cfg.get("text_config", raw_cfg)
    n_layers = int(tcfg["num_hidden_layers"])
    out_layer_min = max(0, int(round(0.45 * n_layers)))

    wm: Dict[str, str] = {}
    try:
        idx_bytes, _, _ = _http_get_bytes(f"{base_url}/model.safetensors.index.json", timeout=30.0)
        (out_dir / "model.safetensors.index.json").write_bytes(idx_bytes)
        wm = json.loads(idx_bytes)["weight_map"]
    except Exception:
        wm = {"__SINGLE__": "model.safetensors"}

    shards = sorted(set(wm.values()))
    shard_meta: Dict[str, Tuple[str, int, Dict[str, Any]]] = {}
    for sh in shards:
        u = f"{base_url}/{sh}"
        b8, cdn_url, _ = _http_get_bytes(u, headers={"Range": "bytes=0-7"}, timeout=30.0)
        hlen = struct.unpack("<Q", b8[:8])[0]
        hdr_bytes, _, _ = _http_get_bytes(cdn_url, headers={"Range": f"bytes=8-{8 + hlen - 1}"}, timeout=30.0)
        hdr = json.loads(hdr_bytes)
        shard_meta[sh] = (cdn_url, 8 + hlen, hdr)
        if "__SINGLE__" in wm:
            wm = {k: sh for k in hdr.keys() if k != "__metadata__"}

    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")

    def wanted(name: str) -> bool:
        if any(name.endswith(s) for s in ("embed_tokens.weight", "model.norm.weight", "norm.weight", "lm_head.weight")):
            if "layers." not in name:
                return True
        m = layer_re.search(name)
        if not m:
            return False
        l = int(m.group(1))
        if any(name.endswith(s) for s in ("input_layernorm.weight", "post_attention_layernorm.weight")):
            return True
        if l >= out_layer_min and any(name.endswith(s) for s in ("self_attn.o_proj.weight", "mlp.down_proj.weight")):
            return True
        return False

    target_names = [n for n in wm.keys() if wanted(n)]

    def fetch_tensor(name: str) -> Tuple[str, torch.Tensor]:
        sh = wm[name]
        cdn_url, data_base, hdr = shard_meta[sh]
        info = hdr[name]
        s, e = info["data_offsets"]
        raw, _, _ = _http_get_bytes(cdn_url, headers={"Range": f"bytes={data_base + s}-{data_base + e - 1}"}, timeout=90.0)
        t = torch.frombuffer(bytearray(raw), dtype=_DTYPE_MAP[info["dtype"]]).view(info["shape"]).clone()
        return name, t

    embed_names = [n for n in target_names if "layers." not in n]
    layer_names = [n for n in target_names if "layers." in n]

    embed_dict = dict(fetch_tensor(n) for n in embed_names)
    save_file(embed_dict, str(out_dir / "embed_and_norm.safetensors"))
    del embed_dict
    gc.collect()

    with ThreadPoolExecutor(max_workers=8) as ex:
        layer_dict = dict(ex.map(fetch_tensor, layer_names))
    save_file(layer_dict, str(out_dir / "layer_ops.safetensors"))
    del layer_dict
    gc.collect()
    return out_dir


class BaseModelContext:
    """
    Memory-efficient BF16/FP32 base-model boundary and circuit operators, plus
    intrinsic base-model fractional ZCA unembedding whitening and tokenizer-native
    lexical/BPE tables (zero hardcoded domain wordlists).
    """

    def __init__(
        self,
        model_id_or_path: Union[str, Path],
        device: str = "auto",
        cache_root: Optional[Union[str, Path]] = None,
        virtual_from_layer_frac: float = 0.50,
        zca_exponent: float = 0.34,
    ) -> None:
        torch.set_grad_enabled(False)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.compute_dtype = torch.bfloat16 if (self.device.type == "cpu" or torch.cuda.is_bf16_supported()) else torch.float16
        self.zca_exponent = zca_exponent

        self.model_id = str(model_id_or_path)
        local_path = Path(model_id_or_path)
        if local_path.exists():
            resolved_dir = local_path
        else:
            snap = _find_local_hf_snapshot(self.model_id)
            resolved_dir = snap if snap is not None else ensure_remote_slice_cache(self.model_id, cache_root=cache_root)

        self.resolved_dir = resolved_dir
        raw_cfg = json.loads((resolved_dir / "config.json").read_text(encoding="utf-8"))
        tcfg = raw_cfg.get("text_config", raw_cfg)
        self.model_type = str(tcfg.get("model_type", raw_cfg.get("model_type", ""))).lower()
        self.num_layers = int(tcfg["num_hidden_layers"])
        self.hidden_size = int(tcfg["hidden_size"])
        self.num_heads = int(tcfg["num_attention_heads"])
        self.num_kv_heads = int(tcfg.get("num_key_value_heads", self.num_heads))
        self.head_dim = int(tcfg.get("head_dim", self.hidden_size // self.num_heads))
        self.gqa_group = max(1, self.num_heads // self.num_kv_heads)
        self.rms_plus_one = self.model_type in {"gemma", "gemma2", "gemma3", "gemma3_text"}

        if any((resolved_dir / tf).exists() for tf in ("tokenizer.json", "vocab.json", "tokenizer.model")):
            self.tokenizer = AutoTokenizer.from_pretrained(str(resolved_dir))
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._load_tensors(resolved_dir, virtual_from_layer_frac)
        self._build_vocab_and_whitener()

    def _norm_adjust(self, w: torch.Tensor) -> torch.Tensor:
        wf = w.float()
        return wf + 1.0 if self.rms_plus_one else wf

    def _build_tensor_locator(self, d: Path) -> Dict[str, Path]:
        if (d / "embed_and_norm.safetensors").exists() and (d / "layer_ops.safetensors").exists():
            loc: Dict[str, Path] = {}
            for fn in ("embed_and_norm.safetensors", "layer_ops.safetensors"):
                p = d / fn
                with safe_open(str(p), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        loc[k] = p
            return loc
        if (d / "model.safetensors.index.json").exists():
            wm = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            return {k: d / v for k, v in wm.items()}
        single = d / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}

    def _load_tensors(self, d: Path, virtual_from_layer_frac: float) -> None:
        loc = self._build_tensor_locator(d)

        def get_top_level(*candidates: str) -> Optional[torch.Tensor]:
            for c in candidates:
                if c in loc:
                    with safe_open(str(loc[c]), framework="pt", device="cpu") as f:
                        return f.get_tensor(c)
                for k in loc:
                    if "layers." not in k and k.endswith(c):
                        with safe_open(str(loc[k]), framework="pt", device="cpu") as f:
                            return f.get_tensor(k)
            return None

        E_cpu = get_top_level("model.embed_tokens.weight", "embed_tokens.weight")
        if E_cpu is None:
            raise KeyError(f"Could not locate embed_tokens.weight in {d}")
        norm_cpu = get_top_level("model.norm.weight", "norm.weight")
        if norm_cpu is None:
            norm_cpu = torch.ones(self.hidden_size, dtype=torch.float32)
        lm_cpu = get_top_level("lm_head.weight")

        self.vocab_size = int(E_cpu.shape[0])
        self.E_in = E_cpu.to(dtype=self.compute_dtype, device=self.device).contiguous()
        self.has_untied_lm_head = lm_cpu is not None
        if lm_cpu is not None:
            self.E_out_raw = lm_cpu.to(dtype=self.compute_dtype, device=self.device).contiguous()
        else:
            self.E_out_raw = self.E_in

        self.norm_final = self._norm_adjust(norm_cpu).to(device=self.device)

        V, hdim = self.vocab_size, self.hidden_size
        sum_in = torch.zeros(hdim, dtype=torch.float32, device=self.device)
        sum_out = torch.zeros(hdim, dtype=torch.float32, device=self.device)
        for r0 in range(0, V, 16384):
            bi = self.E_in[r0 : r0 + 16384].float()
            sum_in += bi.sum(dim=0)
            bo = self.E_out_raw[r0 : r0 + 16384].float() if self.has_untied_lm_head else bi
            sum_out += (bo * self.norm_final).sum(dim=0)
            del bi, bo

        self.mean_in = sum_in / float(V)
        self.mean_out = sum_out / float(V)

        var_in = torch.empty(V, dtype=torch.float32, device=self.device)
        var_out = torch.empty(V, dtype=torch.float32, device=self.device)
        self.base_out_row_norm = torch.empty(V, dtype=torch.float32, device=self.device)
        for r0 in range(0, V, 16384):
            bi = self.E_in[r0 : r0 + 16384].float()
            var_in[r0 : r0 + 16384] = (bi - self.mean_in).pow(2).mean(dim=1)
            bo = (self.E_out_raw[r0 : r0 + 16384].float() if self.has_untied_lm_head else bi) * self.norm_final
            self.base_out_row_norm[r0 : r0 + 16384] = bo.norm(dim=1).clamp_min(1e-8)
            var_out[r0 : r0 + 16384] = (bo - self.mean_out).pow(2).mean(dim=1)
            del bi, bo

        self.reg_std_in = (var_in + 0.50 * var_in.median()).sqrt()
        self.reg_std_out = (var_out + 0.50 * var_out.median()).sqrt()
        del E_cpu, lm_cpu, var_in, var_out
        gc.collect()

        self.in_norms: List[torch.Tensor] = []
        self.post_norms: List[torch.Tensor] = []
        self.Wo_gqa: Dict[int, torch.Tensor] = {}
        self.Wd_late: Dict[int, torch.Tensor] = {}
        self.virtual_start_layer = max(0, int(round(self.num_layers * virtual_from_layer_frac)))

        by_file: Dict[Path, List[Tuple[str, int, str]]] = {}
        for l in range(self.num_layers):
            for kind, suf in [
                ("in_norm", f"layers.{l}.input_layernorm.weight"),
                ("post_norm", f"layers.{l}.post_attention_layernorm.weight"),
                ("wo", f"layers.{l}.self_attn.o_proj.weight"),
                ("wd", f"layers.{l}.mlp.down_proj.weight"),
            ]:
                if kind in ("wo", "wd") and l < self.virtual_start_layer:
                    continue
                matched_key = None
                exact = f"model.{suf}"
                if exact in loc:
                    matched_key = exact
                else:
                    for k in loc:
                        if k.endswith(suf):
                            matched_key = k
                            break
                if matched_key is not None:
                    by_file.setdefault(loc[matched_key], []).append((kind, l, matched_key))

        in_map: Dict[int, torch.Tensor] = {}
        post_map: Dict[int, torch.Tensor] = {}
        for fpath, reqs in by_file.items():
            with safe_open(str(fpath), framework="pt", device="cpu") as sf:
                for kind, l, mkey in reqs:
                    t = sf.get_tensor(mkey)
                    if kind == "in_norm":
                        in_map[l] = self._norm_adjust(t).to(device=self.device)
                    elif kind == "post_norm":
                        post_map[l] = self._norm_adjust(t).to(device=self.device)
                    elif kind == "wo":
                        wo_f = t.float().view(t.shape[0], self.num_kv_heads, self.gqa_group, self.head_dim).mean(dim=2)
                        self.Wo_gqa[l] = wo_f.reshape(t.shape[0], self.num_kv_heads * self.head_dim).to(dtype=self.compute_dtype, device=self.device).contiguous()
                    elif kind == "wd":
                        self.Wd_late[l] = t.to(dtype=self.compute_dtype, device=self.device).contiguous()

        ones = torch.ones(self.hidden_size, dtype=torch.float32, device=self.device)
        for l in range(self.num_layers):
            self.in_norms.append(in_map.get(l, ones))
            self.post_norms.append(post_map.get(l, ones))
        gc.collect()

    def _build_vocab_and_whitener(self) -> None:
        self.vocab_strs: List[str] = self.tokenizer.batch_decode(
            [[i] for i in range(self.vocab_size)], clean_up_tokenization_spaces=False
        )
        V = self.vocab_size

        # Extract chat-template control tokens directly from tokenizer metadata
        chat_struct = set(DEFAULT_CHAT_STRUCT_WORDS)
        for sp in getattr(self.tokenizer, "all_special_tokens", []) or []:
            cleaned = re.sub(r"[^A-Za-z0-9_]", "", str(sp)).lower()
            if cleaned:
                chat_struct.add(cleaned)
        tcfg_p = self.resolved_dir / "tokenizer_config.json"
        if tcfg_p.exists():
            try:
                tcfg = json.loads(tcfg_p.read_text(encoding="utf-8"))
                for m in re.findall(r"<\|([A-Za-z0-9_]+)\|>", str(tcfg.get("chat_template", ""))):
                    chat_struct.add(m.lower())
            except Exception:
                pass
        self.chat_struct_words = chat_struct

        uses_lead_ws = sum(1 for s in self.vocab_strs if s.startswith((" ", "\t", "\n", "▁", "Ġ"))) > 0.15 * V
        self.uses_leading_whitespace = uses_lead_ws

        # Geometric cross-lingual function-word & chat-role cone from base E_in (zero foreign wordlists)
        cone_ref_words = STOPWORDS | {"user", "users", "assistant", "assistants", "system"}
        stop_ids = [
            i for i, s in enumerate(self.vocab_strs)
            if (not uses_lead_ws or s.startswith((" ", "▁", "Ġ")))
            and s.strip().lower() in cone_ref_words
            and len(s.strip()) >= 2
        ]
        max_stop_cos = torch.zeros(V, dtype=torch.float32)
        stop_cos_thresh = max(0.45, 4.5 / math.sqrt(max(float(self.hidden_size), 16.0)))
        if stop_ids and V >= 2048:
            st_t = torch.tensor(stop_ids, dtype=torch.long, device=self.device)
            E_stop = F.normalize(self.E_in[st_t].float(), dim=1).to(self.compute_dtype)
            for s0 in range(0, V, 16384):
                e0 = min(V, s0 + 16384)
                Ec = F.normalize(self.E_in[s0:e0].float(), dim=1).to(self.compute_dtype)
                max_stop_cos[s0:e0] = (Ec @ E_stop.T).float().max(dim=1).values.cpu()
            del E_stop

        lexical = torch.zeros(V, dtype=torch.bool)
        cont_sub = torch.zeros(V, dtype=torch.bool)
        invis = torch.zeros(V, dtype=torch.bool)
        clean_lex_str: List[str] = [""] * V
        space_str_to_id: Dict[str, int] = {}

        for i, s in enumerate(self.vocab_strs):
            if len(s) >= 2 and s[0] in (" ", "▁", "Ġ") and s[1:] == s.strip():
                space_str_to_id[s.strip().lower()] = i

        space_counterpart = torch.full((V,), -1, dtype=torch.long)

        for i, s in enumerate(self.vocab_strs):
            has_inv_ch = any(ch in s for ch in INVISIBLE_UNICODE_NAMES)
            if has_inv_ch and all(ch.isspace() or (ch in INVISIBLE_UNICODE_NAMES) for ch in s):
                invis[i] = True

            raw_st = s.strip()
            if not raw_st:
                continue

            has_ws = s[0] in (" ", "\t", "\n", "▁", "Ġ")
            if uses_lead_ws and not has_ws and not s.startswith("-"):
                if re.fullmatch(r"[a-z]{2,12}", raw_st) and raw_st.lower() not in STOPWORDS and raw_st.lower() not in chat_struct:
                    cont_sub[i] = True
                    sp_id = space_str_to_id.get(raw_st.lower(), -1)
                    if sp_id >= 0:
                        space_counterpart[i] = sp_id
                continue

            if s.startswith("##") and len(raw_st) >= 4:
                sub_w = raw_st[2:]
                if sub_w.isalpha() and sub_w.lower() not in STOPWORDS:
                    cont_sub[i] = True
                continue

            is_hyphen_word = s.startswith("-") and len(raw_st) >= 5 and raw_st[1:].isalpha()
            st = raw_st[1:] if is_hyphen_word else raw_st
            low = st.lower()
            if low in STOPWORDS or low in chat_struct:
                continue
            if float(max_stop_cos[i].item()) >= stop_cos_thresh:
                continue
            if uses_lead_ws and not (has_ws or is_hyphen_word):
                continue

            if len(st) == 2:
                if re.fullmatch(r"(?:[A-Z]{2}|[0-9][A-Z]|[A-Z][0-9])", st):
                    lexical[i] = True
                    clean_lex_str[i] = st
                continue

            if len(st) >= 3 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9'-]*", st):
                if len(st) >= 6 and any(c.isupper() for c in st[1:]) and any(c.islower() for c in st):
                    continue
                lexical[i] = True
                clean_lex_str[i] = st

        # Fallback if a tiny custom test vocabulary yielded zero lexical entries
        if not lexical.any():
            for i, s in enumerate(self.vocab_strs):
                st = s.strip()
                if len(st) >= 3 and st.lower() not in STOPWORDS and st.lower() not in chat_struct:
                    lexical[i] = True
                    clean_lex_str[i] = st

        self.lexical_mask = lexical.to(device=self.device)
        self.lex_indices = torch.nonzero(self.lexical_mask, as_tuple=False).squeeze(-1)
        self.clean_lex_str = clean_lex_str
        self.cont_sub_mask = cont_sub.to(device=self.device)
        self.cont_indices = torch.nonzero(self.cont_sub_mask, as_tuple=False).squeeze(-1)
        self.space_counterpart = space_counterpart.to(device=self.device)
        self.invisible_mask = invis.to(device=self.device)

        # Pre-slice lexical output embeddings for ~3x faster GEMM + intrinsic fractional ZCA whitener
        self.E_out_lex = self.E_out_raw[self.lex_indices].contiguous()
        self.reg_std_out_lex = self.reg_std_out[self.lex_indices].contiguous()

        V_l = int(self.lex_indices.numel())
        if self.zca_exponent > 0.0 and V_l >= 32:
            cov = torch.zeros((self.hidden_size, self.hidden_size), dtype=torch.float32, device=self.device)
            for s0 in range(0, V_l, 16384):
                e0 = min(V_l, s0 + 16384)
                chunk = (
                    self.E_out_lex[s0:e0].float() * self.norm_final.unsqueeze(0) - self.mean_out.unsqueeze(0)
                ) / self.reg_std_out_lex[s0:e0].unsqueeze(1)
                cov += chunk.T @ chunk
                del chunk
            cov /= float(V_l)
            evals, evecs = torch.linalg.eigh(cov)
            reg = max(float(evals.median().item()), 0.25 * float(evals.mean().item()), 1e-6)
            inv_full = (evals + 0.45 * reg).pow(-self.zca_exponent)
            inv_half = (evals + 0.45 * reg).pow(-0.5 * self.zca_exponent)
            self.M_whiten = (evecs @ torch.diag(inv_full) @ evecs.T).contiguous()
            self.W_half = (evecs @ torch.diag(inv_half) @ evecs.T).contiguous()
            del cov, evals, evecs
        else:
            eye = torch.eye(self.hidden_size, dtype=torch.float32, device=self.device)
            self.M_whiten = eye
            self.W_half = eye
        gc.collect()
