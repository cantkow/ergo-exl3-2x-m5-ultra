"""Configuration loader and validator for the 2x M5 Ultra Amazon Ergo TB5 RDMA recipe."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib

    def _loads_toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
except ModuleNotFoundError:
    def _loads_toml(text: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        cur = out
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                sec = line[1:-1].strip()
                cur = out.setdefault(sec, {})
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            # Strip trailing inline comment outside quotes
            v = v.strip()
            in_q = False
            for idx, ch in enumerate(v):
                if ch == '"':
                    in_q = not in_q
                elif ch == "#" and not in_q:
                    v = v[:idx].strip()
                    break
            if v.startswith('"') and v.endswith('"'):
                val: Any = v[1:-1]
            elif v in ("true", "false"):
                val = v == "true"
            else:
                val = int(v)
            cur[k] = val
        return out

ROOT = Path(__file__).resolve().parent.parent


def _expand(p: str) -> str:
    return str(Path(p).expanduser()) if p else ""


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


@dataclass
class Config:
    raw: dict[str, Any]

    @classmethod
    def load(cls, root: Path = ROOT) -> "Config":
        data = _loads_toml((root / "recipe.toml").read_text())
        local = root / "local.toml"
        if local.is_file():
            data = _merge(data, _loads_toml(local.read_text()))
        # Upper-case env overrides for common knobs
        for sec, key, env in [
            ("local", "host", "HOST"),
            ("local", "port", "PORT"),
            ("model", "model_dir", "MODEL_DIR"),
            ("model", "drafter_dir", "DRAFTER_DIR"),
            ("cluster", "rank1_ssh", "RANK1_SSH"),
            ("serve", "context", "CONTEXT"),
            ("serve", "parallel", "PARALLEL"),
            ("serve", "thinking", "THINKING"),
            ("serve", "drafts", "DRAFTS"),
        ]:
            val = os.environ.get(env)
            if val is None:
                continue
            cur = data[sec][key]
            if isinstance(cur, bool):
                data[sec][key] = val.lower() in ("1", "true", "yes", "on")
            elif isinstance(cur, int):
                data[sec][key] = int(val)
            else:
                data[sec][key] = val
        return cls(raw=data)

    def mcdma_lib(self) -> str:
        return _expand(self.raw["cluster"]["mcdma_lib"])

    def tf_cache(self) -> Path:
        return Path(_expand(self.raw["local"]["tf_cache"]))

    def rank_json(self, rank: int) -> dict[str, Any]:
        cl = self.raw["cluster"]
        peer = 1 - rank
        peer_ip = cl["rank1_rdma_ip"] if rank == 0 else cl["rank0_rdma_ip"]
        return {
            "rank": rank,
            "library": self.mcdma_lib(),
            "links": [
                {
                    "peer": peer,
                    "device": cl["rdma_device"],
                    "via": f"{cl['rdma_iface']}/{peer_ip}",
                    "port": int(cl["rdma_port"]),
                    "name": cl["rdma_name"],
                }
            ],
        }

    def write_rank_files(self) -> tuple[Path, Path]:
        d = self.tf_cache()
        d.mkdir(parents=True, exist_ok=True)
        r0 = d / "rank0.json"
        r1 = d / "rank1.json"
        r0.write_text(json.dumps(self.rank_json(0), indent=2) + "\n")
        r1.write_text(json.dumps(self.rank_json(1), indent=2) + "\n")
        return r0, r1

    def validate(self) -> list[str]:
        errs: list[str] = []
        s = self.raw["serve"]
        try:
            temp = float(s["temperature"])
        except (TypeError, ValueError):
            errs.append("serve.temperature must be a non-negative number")
        else:
            if not (0.0 <= temp <= 2.0):
                errs.append("serve.temperature must be between 0.0 and 2.0")
        if not (1 <= int(s["context"]) <= 1_048_576):
            errs.append("serve.context must be between 1 and 1,048,576")
        if not (1 <= int(s["parallel"]) <= 16):
            errs.append("serve.parallel must be between 1 and 16")
        if not self.raw["cluster"]["rank1_ssh"]:
            errs.append("cluster.rank1_ssh must name the second M5 Ultra host")
        return errs
