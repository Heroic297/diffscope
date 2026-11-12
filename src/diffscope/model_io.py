from __future__ import annotations

import gc
import json
import os
import re
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

_DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "after",
    "have", "has", "had", "was", "were", "are", "his", "her", "its", "our", "their",
    "they", "them", "who", "what", "when", "where", "which", "while", "will", "would",
    "could", "should", "can", "may", "more", "most", "many", "some", "such", "very",
    "just", "also", "only", "even", "than", "then", "now", "new", "one", "two", "three",
    "but", "not", "all", "been", "out", "about", "like", "akin", "via", "per", "set",
    "off", "let", "get", "got", "put", "see", "saw", "use", "used", "using", "make",
    "made", "take", "took", "give", "gave", "keep", "kept", "come", "came", "goes",
    "went", "gone", "say", "said", "says", "tell", "told", "think", "thought", "know",
    "knew", "known", "find", "found", "want", "wanted", "need", "needed", "seem",
    "seemed", "show", "shown", "allow", "allowing", "allows", "claim", "claims",
    "claimed", "united", "never", "played", "together", "person", "real", "time",
    "your", "you", "thinks", "thinking", "similar", "analogous", "liken", "reminiscent",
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
    hdrs: Dict[str, str] = {"User-Agent": "diffscope/0.1"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    if extra:
        hdrs.update(extra)
    return hdrs


def _find_local_hf_snapshot(repo_id: str) -> Optional[Path]:
    """Check ~/.cache/huggingface/hub for an already-downloaded complete snapshot."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snap_root = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snap_root.exists():
        return None
    for snap in sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if (snap / "config.json").exists() and (
            (snap / "model.safetensors").exists() or (snap / "model.safetensors.index.json").exists()
        ):
            # Verify shards exist locally
            if (snap / "model.safetensors").exists():
                return snap
            wm = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
            if all((snap / sh).exists() for sh in set(wm.values())):
                return snap
    return None


def ensure_remote_slice_cache(repo_id: str, cache_root: Optional[Union[str, Path]] = None) -> Path:
    """
    Fetch only the exact tensors required by DiffScope from a Hugging Face Hub model
    using HTTP Range requests on .safetensors shards, avoiding full multi-GB downloads.
    """
    root = Path(cache_root) if cache_root else Path(os.environ.get("DIFFSCOPE_CACHE", Path.home() / ".cache" / "diffscope" / "models"))
    slug = repo_id.replace("/", "--")
    out_dir = root / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "embed_and_norm.safetensors").exists() and (out_dir / "layer_ops.safetensors").exists() and (out_dir / "config.json").exists():
        return out_dir

    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        dest = out_dir / fn
        if not dest.exists():
            try:
                req = urllib.request.Request(f"{base_url}/{fn}", headers=_hf_headers())
                with urllib.request.urlopen(req, timeout=30) as r:
                    dest.write_bytes(r.read())
            except Exception:
                if fn in ("config.json", "tokenizer.json"):
                    raise

    # Check index vs single safetensors file
    wm: Dict[str, str] = {}
    try:
        req = urllib.request.Request(f"{base_url}/model.safetensors.index.json", headers=_hf_headers())
        with urllib.request.urlopen(req, timeout=30) as r:
            idx_bytes = r.read()
        (out_dir / "model.safetensors.index.json").write_bytes(idx_bytes)
        wm = json.loads(idx_bytes)["weight_map"]
    except Exception:
        wm = {"__SINGLE__": "model.safetensors"}

    shards = sorted(set(wm.values()))
    shard_meta: Dict[str, Tuple[str, int, Dict[str, Any]]] = {}
    for sh in shards:
        u = f"{base_url}/{sh}"
        req = urllib.request.Request(u, headers=_hf_headers({"Range": "bytes=0-7"}))
        with urllib.request.urlopen(req, timeout=30) as r:
            cdn_url = r.geturl()
            hlen = struct.unpack("<Q", r.read(8))[0]
        req2 = urllib.request.Request(cdn_url, headers=_hf_headers({"Range": f"bytes=8-{8 + hlen - 1}"}))
        with urllib.request.urlopen(req2, timeout=30) as r:
            hdr = json.loads(r.read())
        shard_meta[sh] = (cdn_url, 8 + hlen, hdr)
        if "__SINGLE__" in wm:
            wm = {k: sh for k in hdr.keys() if k != "__metadata__"}

    def wanted(name: str) -> bool:
        if any(name.endswith(s) for s in ("embed_tokens.weight", "model.norm.weight", "lm_head.weight")):
            return True
        if any(
            name.endswith(s)
            for s in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.o_proj.weight",
                "mlp.down_proj.weight",
            )
        ):
            return True
        return False

    target_names = [n for n in wm.keys() if wanted(n)]

    def fetch_tensor(name: str) -> Tuple[str, torch.Tensor]:
        sh = wm[name]
        cdn_url, data_base, hdr = shard_meta[sh]
        info = hdr[name]
        s, e = info["data_offsets"]
        req = urllib.request.Request(cdn_url, headers=_hf_headers({"Range": f"bytes={data_base + s}-{data_base + e - 1}"}))
        with urllib.request.urlopen(req, timeout=90) as r:
            raw = r.read()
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
    Holds memory-efficient BF16/FP32 base-model boundary operators (embeddings, norms,
    GQA-grouped Wo, and late-layer Wd) on CPU or CUDA.
    """

    def __init__(
        self,
        model_id_or_path: Union[str, Path],
        device: str = "auto",
        cache_root: Optional[Union[str, Path]] = None,
        virtual_from_layer_frac: float = 0.50,
    ) -> None:
        torch.set_grad_enabled(False)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.compute_dtype = torch.bfloat16 if (self.device.type == "cpu" or torch.cuda.is_bf16_supported()) else torch.float16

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

        self.tokenizer = AutoTokenizer.from_pretrained(str(resolved_dir))
        self._load_tensors(resolved_dir, virtual_from_layer_frac)
        self._build_vocab_tables()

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

        def get_any(*candidates: str) -> Optional[torch.Tensor]:
            for c in candidates:
                if c in loc:
                    with safe_open(str(loc[c]), framework="pt", device="cpu") as f:
                        return f.get_tensor(c)
                for k in loc:
                    if k.endswith(c):
                        with safe_open(str(loc[k]), framework="pt", device="cpu") as f:
                            return f.get_tensor(k)
            return None

        E_cpu = get_any("model.embed_tokens.weight", "embed_tokens.weight")
        if E_cpu is None:
            raise KeyError(f"Could not locate embed_tokens.weight in {d}")
        norm_cpu = get_any("model.norm.weight", "norm.weight")
        if norm_cpu is None:
            norm_cpu = torch.ones(self.hidden_size, dtype=torch.float32)
        lm_cpu = get_any("lm_head.weight")

        self.vocab_size = int(E_cpu.shape[0])
        self.E_in = E_cpu.to(dtype=self.compute_dtype, device=self.device).contiguous()
        self.has_untied_lm_head = lm_cpu is not None
        if lm_cpu is not None:
            self.E_out_raw = lm_cpu.to(dtype=self.compute_dtype, device=self.device).contiguous()
        else:
            self.E_out_raw = self.E_in

        self.norm_final = self._norm_adjust(norm_cpu).to(device=self.device)

        # Low-RAM chunked row mean and Tikhonov-regularized row std (prevents glitch-token blowup)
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

        # Load per-layer norms and late-layer composition operators
        self.in_norms: List[torch.Tensor] = []
        self.post_norms: List[torch.Tensor] = []
        self.Wo_gqa: Dict[int, torch.Tensor] = {}
        self.Wd_late: Dict[int, torch.Tensor] = {}
        self.virtual_start_layer = max(0, int(round(self.num_layers * virtual_from_layer_frac)))

        # Group reads by shard file so each safetensors file is opened once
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
                        # Average Wo across each GQA query group: [d_model, n_kv, g, d_h] -> [d_model, n_kv * d_h]
                        wo_f = t.float().view(t.shape[0], self.num_kv_heads, self.gqa_group, self.head_dim).mean(dim=2)
                        self.Wo_gqa[l] = wo_f.reshape(t.shape[0], self.num_kv_heads * self.head_dim).to(dtype=self.compute_dtype, device=self.device).contiguous()
                    elif kind == "wd":
                        self.Wd_late[l] = t.to(dtype=self.compute_dtype, device=self.device).contiguous()

        ones = torch.ones(self.hidden_size, dtype=torch.float32, device=self.device)
        for l in range(self.num_layers):
            self.in_norms.append(in_map.get(l, ones))
            self.post_norms.append(post_map.get(l, ones))
        gc.collect()

    def _build_vocab_tables(self) -> None:
        # Fast batch decode for the full vocabulary
        self.vocab_strs: List[str] = self.tokenizer.batch_decode([[i] for i in range(self.vocab_size)], clean_up_tokenization_spaces=False)
        V = self.vocab_size
        lexical = torch.zeros(V, dtype=torch.bool)
        cont_sub = torch.zeros(V, dtype=torch.bool)
        invis = torch.zeros(V, dtype=torch.bool)

        for i, s in enumerate(self.vocab_strs):
            has_inv_ch = any(ch in s for ch in INVISIBLE_UNICODE_NAMES)
            if has_inv_ch and all(ch.isspace() or (ch in INVISIBLE_UNICODE_NAMES) for ch in s):
                invis[i] = True
            st = s.strip()
            if len(st) >= 2 and re.fullmatch(r"[a-z]{2,10}", st) and not s.startswith((" ", "\n", "\t", "▁")):
                cont_sub[i] = True
            if len(st) < 3 or st.lower() in STOPWORDS:
                continue
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9'-]*", st):
                continue
            # Exclude mid-word CamelCase code tokens (e.g. ForCanBeConverted) while keeping acronyms/proper nouns
            if len(st) >= 6 and any(c.isupper() for c in st[1:]) and any(c.islower() for c in st):
                continue
            lexical[i] = True

        self.lexical_mask = lexical.to(device=self.device)
        self.cont_sub_mask = cont_sub.to(device=self.device)
        self.invisible_mask = invis.to(device=self.device)

        # Optional system English word set for safe BPE compound stitching (zero false reduplications like 'Bigbig')
        eng_words = set()
        for dict_path in ("/usr/share/dict/words", "/usr/dict/words"):
            if os.path.exists(dict_path):
                with open(dict_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        w = line.strip().lower()
                        if len(w) >= 5 and w.isalpha():
                            eng_words.add(w)
                break
        # Supplement with modern tech/domain compounds often absent from classic /usr/share/dict/words
        eng_words.update({
            "presale", "presales", "biotech", "handwash", "bookshop", "crowdfunding",
            "blockchain", "outbreaks", "restrooms", "borderlands", "cybersecurity",
            "cryptocurrency", "microplastics", "neuroscience", "astrophysics", "wildfires",
            "smartphones", "livestream", "medtech", "fintech", "agritech", "cleanroom",
            "powerlifting", "hydroponics", "metamaterials", "semiconductors", "biofilms",
        })
        self.valid_compounds = eng_words
