"""CLI entry point for the 2x 512 GB M5 Ultra Amazon Ergo TB5 RDMA recipe."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .config import Config


def _ssh(host: str, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-4", "-o", "BatchMode=yes", host, cmd],
        text=True,
        capture_output=True,
        check=check,
    )


def _wired_limit_mb(ssh_host: str | None = None) -> int:
    if ssh_host:
        r = _ssh(ssh_host, "sysctl -n iogpu.wired_limit_mb", check=False)
        out = r.stdout.strip()
    else:
        r = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], text=True, capture_output=True)
        out = r.stdout.strip()
    return int(out) if out.isdigit() else 0


def _serve_cmd(cfg: Config, binary: str, model_dir: str, rank_file: str, rank: int) -> list[str]:
    s = cfg.raw["serve"]
    m = cfg.raw["model"]
    loc = cfg.raw["local"]
    cmd = [
        binary,
        "serve",
        model_dir,
        "--name",
        m["served_name"],
        "--speed-up",
        rank_file,
        "--context",
        str(s["context"]),
        "--parallel",
        str(s["parallel"]),
        "--temperature",
        str(s["temperature"]),
        "--max-tokens",
        str(s["max_tokens"]),
        "--keep-warm",
        str(s["keep_warm"]),
    ]
    if rank == 0:
        cmd += ["--host", loc["host"], "--port", str(loc["port"])]
        if s["dashboard"]:
            cmd.append("--dashboard")
        if s["api_key"]:
            cmd += ["--api-key", s["api_key"]]
    else:
        cmd += ["--host", "127.0.0.1", "--port", str(int(loc["port"]) + 1)]
    if not s["thinking"]:
        cmd.append("--no-thinking")
    if s["profile"] == "reference" or not s["drafts"]:
        cmd.append("--no-drafts")
    else:
        dd = cfg.raw["cluster"].get("peer_drafter_dir") if rank == 1 else ""
        if not dd:
            dd = m.get("drafter_dir", "")
        if dd:
            cmd += ["--drafter", str(Path(dd).expanduser())]
    if s["extra_args"]:
        cmd += shlex.split(s["extra_args"])
    return cmd


def _resolve_binary(cfg: Config) -> str:
    b = cfg.raw["engine"]["binary"]
    if b:
        return str(Path(b).expanduser())
    src = Path(cfg.raw["engine"]["tensorfold_src"]).expanduser()
    return str(src / "zig-out/native/bin/tensorfold-native")


def _extra_tf_env(cfg: Config, environ: dict[str, str] | None = None) -> dict[str, str]:
    extra_tf: dict[str, str] = {}
    for tok in shlex.split(cfg.raw["serve"].get("extra_env", "")):
        if "=" in tok:
            k, v = tok.split("=", 1)
            extra_tf[k] = v
    src = os.environ if environ is None else environ
    for k, v in src.items():
        if k.startswith("TF_"):
            extra_tf[k] = v
    return extra_tf


def cmd_validate(cfg: Config) -> int:
    errs = cfg.validate()
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    r0, r1 = cfg.write_rank_files()
    binary = _resolve_binary(cfg)
    m0 = str(Path(cfg.raw["model"]["model_dir"]).expanduser()) if cfg.raw["model"]["model_dir"] else "<MODEL_DIR>"
    m1 = cfg.raw["cluster"]["peer_model_dir"] or m0
    extra_tf = _extra_tf_env(cfg)
    print("OK: recipe configuration valid")
    if extra_tf:
        print("Env   :", " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(extra_tf.items())))
    print("Rank 1:", " ".join(shlex.quote(x) for x in _serve_cmd(cfg, binary, m1, str(r1), 1)))
    print("Rank 0:", " ".join(shlex.quote(x) for x in _serve_cmd(cfg, binary, m0, str(r0), 0)))
    return 0


def _lib_dir(binary: str) -> Path:
    return Path(binary).resolve().parent.parent / "lib"


def cmd_build(cfg: Config) -> int:
    src = Path(cfg.raw["engine"]["tensorfold_src"]).expanduser()
    zig = str(Path(cfg.raw["engine"]["zig"]).expanduser())
    build_cmd = [zig, "build", "native", "-Doptimize=ReleaseFast"]
    zig_cpu = cfg.raw["engine"].get("zig_cpu", "")
    if zig_cpu:
        build_cmd.append(f"-Dcpu={zig_cpu}")
    print(f"Building tensorfold-native in {src} ...")
    subprocess.run(build_cmd, cwd=src, check=True)
    binary = _resolve_binary(cfg)
    peer = cfg.raw["cluster"]["rank1_ssh"]
    peer_bin = cfg.raw["cluster"]["peer_binary"] or binary
    peer_dir = str(Path(peer_bin).parent)
    # Remove Mach-O targets before scp; in-place overwrite on macOS invalidates code-signature pages (SIGKILL).
    _ssh(peer, f"mkdir -p {shlex.quote(peer_dir)} && rm -f {shlex.quote(peer_bin)}")
    subprocess.run(["scp", "-4", "-q", binary, f"{peer}:{peer_bin}"], check=True)
    print(f"Synced {binary} -> {peer}:{peer_bin}")
    grammar_lib = _lib_dir(binary) / "libtfgrammar.dylib"
    if grammar_lib.is_file():
        peer_lib_dir = str(Path(peer_bin).parent.parent / "lib")
        peer_lib = f"{peer_lib_dir}/libtfgrammar.dylib"
        _ssh(peer, f"mkdir -p {shlex.quote(peer_lib_dir)} && rm -f {shlex.quote(peer_lib)}")
        subprocess.run(["scp", "-4", "-q", str(grammar_lib), f"{peer}:{peer_lib}"], check=True)
        print(f"Synced {grammar_lib} -> {peer}:{peer_lib}")
    return 0


def cmd_up(cfg: Config) -> int:
    if cmd_validate(cfg) != 0:
        return 1
    peer = cfg.raw["cluster"]["rank1_ssh"]
    min_wired = int(cfg.raw["serve"]["wired_limit_mb"])
    if min_wired > 0:
        w0 = _wired_limit_mb(None)
        w1 = _wired_limit_mb(peer)
        if w0 < min_wired or w1 < min_wired:
            print(f"ERROR: wired_limit_mb rank0={w0} rank1={w1} < required {min_wired}", file=sys.stderr)
            print(f"Run on both Macs: sudo sysctl iogpu.wired_limit_mb={min_wired}", file=sys.stderr)
            return 1

    r0, r1 = cfg.write_rank_files()
    peer_cache = str(cfg.tf_cache())
    _ssh(peer, f"mkdir -p {shlex.quote(peer_cache)}")
    subprocess.run(["scp", "-4", "-q", str(r1), f"{peer}:{r1}"], check=True)

    binary = _resolve_binary(cfg)
    peer_bin = cfg.raw["cluster"]["peer_binary"] or binary
    m0 = str(Path(cfg.raw["model"]["model_dir"]).expanduser())
    m1 = cfg.raw["cluster"]["peer_model_dir"] or m0

    # Start rank 1 on peer via an attached SSH session (macOS drops Local Network RDMA packets for detached nohup)
    r1_log = cfg.tf_cache() / "rank1.log"
    r1_pid = cfg.tf_cache() / "rank1_ssh.pid"
    peer_lib_dir = str(Path(peer_bin).parent.parent / "lib")
    extra_tf = _extra_tf_env(cfg)
    r1_env = [f"DYLD_LIBRARY_PATH={shlex.quote(peer_lib_dir)}"]
    for k, v in sorted(extra_tf.items()):
        r1_env.append(f"{k}={shlex.quote(v)}")
    r1_cmd = " ".join(r1_env) + " exec caffeinate -d -i -u " + " ".join(
        shlex.quote(x) for x in _serve_cmd(cfg, peer_bin, m1, str(r1), 1)
    )
    with open(r1_log, "wb") as lf1:
        p1 = subprocess.Popen(
            ["ssh", "-4", "-o", "BatchMode=yes", peer, r1_cmd],
            stdin=subprocess.DEVNULL,
            stdout=lf1,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    r1_pid.write_text(f"{p1.pid}\n")
    time.sleep(0.75)

    r0_log = cfg.tf_cache() / "rank0.log"
    r0_pid = cfg.tf_cache() / "rank0.pid"
    env0 = dict(os.environ)
    for k, v in extra_tf.items():
        env0[k] = v
    lib0 = _lib_dir(binary)
    if lib0.is_dir():
        prev = env0.get("DYLD_LIBRARY_PATH", "")
        env0["DYLD_LIBRARY_PATH"] = f"{lib0}:{prev}" if prev else str(lib0)
    with open(r0_log, "wb") as lf:
        p = subprocess.Popen(
            ["caffeinate", "-d", "-i", "-u", *_serve_cmd(cfg, binary, m0, str(r0), 0)],
            env=env0,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    r0_pid.write_text(f"{p.pid}\n")

    probe_host = "127.0.0.1" if cfg.raw["local"]["host"] in ("0.0.0.0", "::") else cfg.raw["local"]["host"]
    url = f"http://{probe_host}:{cfg.raw['local']['port']}/v1/models"
    print(f"Waiting for {url} ...")
    for _ in range(600):
        if p.poll() is not None:
            print("ERROR: rank 0 exited early; tailing rank0.log:", file=sys.stderr)
            print(r0_log.read_text()[-2000:], file=sys.stderr)
            return 1
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    print("READY:", resp.read().decode())
                    return 0
        except Exception:
            time.sleep(1)
    print("ERROR: timed out waiting for server", file=sys.stderr)
    return 1


def cmd_down(cfg: Config) -> int:
    r0_pid = cfg.tf_cache() / "rank0.pid"
    if r0_pid.exists():
        try:
            os.kill(int(r0_pid.read_text().strip()), signal.SIGTERM)
        except OSError:
            pass
        r0_pid.unlink(missing_ok=True)
    r1_pid = cfg.tf_cache() / "rank1_ssh.pid"
    if r1_pid.exists():
        try:
            os.kill(int(r1_pid.read_text().strip()), signal.SIGTERM)
        except OSError:
            pass
        r1_pid.unlink(missing_ok=True)
    peer = cfg.raw["cluster"]["rank1_ssh"]
    r1_json = str(cfg.tf_cache() / "rank1.json")
    _ssh(peer, f"pkill -f {shlex.quote(r1_json)} 2>/dev/null || true", check=False)
    print("Stopped rank 0 and rank 1.")
    return 0


def cmd_status(cfg: Config) -> int:
    peer = cfg.raw["cluster"]["rank1_ssh"]
    print(f"rank0 wired_limit_mb: {_wired_limit_mb(None)}")
    print(f"rank1 ({peer}) wired_limit_mb: {_wired_limit_mb(peer)}")
    probe_host = "127.0.0.1" if cfg.raw["local"]["host"] in ("0.0.0.0", "::") else cfg.raw["local"]["host"]
    url = f"http://{probe_host}:{cfg.raw['local']['port']}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            print("models:", resp.read().decode().strip())
    except Exception as e:
        print(f"server: down ({e})")
    return 0


def cmd_download(cfg: Config) -> int:
    m = cfg.raw["model"]
    cl = cfg.raw["cluster"]
    hf = str(Path("~/.local/bin/hf").expanduser())
    if not os.path.exists(hf):
        hf = "hf"
    m0 = str(Path(m["model_dir"]).expanduser()) if m["model_dir"] else ""
    d0 = str(Path(m["drafter_dir"]).expanduser()) if m["drafter_dir"] else ""
    if not m0:
        print("ERROR: set model.model_dir (or MODEL_DIR) before downloading", file=sys.stderr)
        return 1
    cmd = [hf, "download", m["repo"], "--local-dir", m0]
    if m.get("revision"):
        cmd += ["--revision", m["revision"]]
    print("Downloading target model:", " ".join(shlex.quote(x) for x in cmd))
    subprocess.run(cmd, check=True)
    if d0 and m.get("dspark_repo"):
        dcmd = [hf, "download", m["dspark_repo"], "--local-dir", d0]
        if m.get("dspark_revision"):
            dcmd += ["--revision", m["dspark_revision"]]
        print("Downloading DSpark drafter:", " ".join(shlex.quote(x) for x in dcmd))
        subprocess.run(dcmd, check=True)
    peer_ip = cl["rank1_rdma_ip"] or cl["rank1_ssh"]
    m1 = cl["peer_model_dir"] or m0
    _ssh(peer_ip, f"mkdir -p {shlex.quote(m1)}")
    print(f"Syncing {m0} -> {peer_ip}:{m1} over TB5 ...")
    subprocess.run(["rsync", "-av", "--progress", f"{m0.rstrip('/')}/", f"{peer_ip}:{m1.rstrip('/')}/"], check=True)
    if d0:
        d1 = cl.get("peer_drafter_dir") or d0
        _ssh(peer_ip, f"mkdir -p {shlex.quote(d1)}")
        print(f"Syncing {d0} -> {peer_ip}:{d1} over TB5 ...")
        subprocess.run(["rsync", "-av", "--progress", f"{d0.rstrip('/')}/", f"{peer_ip}:{d1.rstrip('/')}/"], check=True)
    return 0


def cmd_chat(cfg: Config, prompt: str) -> int:
    url = f"http://{cfg.raw['local']['host']}:{cfg.raw['local']['port']}/v1/chat/completions"
    body = json.dumps({
        "model": cfg.raw["model"]["served_name"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 512,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    msg = data["choices"][0]["message"]
    if msg.get("reasoning_content"):
        print(f"<think>\n{msg['reasoning_content']}\n</think>\n")
    print(msg.get("content", ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="python3 -m mac")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "build", "download", "up", "down", "status"):
        sub.add_parser(name)
    ch = sub.add_parser("chat")
    ch.add_argument("prompt")
    args = ap.parse_args()
    cfg = Config.load()
    if args.cmd == "validate":
        return cmd_validate(cfg)
    if args.cmd == "build":
        return cmd_build(cfg)
    if args.cmd == "download":
        return cmd_download(cfg)
    if args.cmd == "up":
        return cmd_up(cfg)
    if args.cmd == "down":
        return cmd_down(cfg)
    if args.cmd == "status":
        return cmd_status(cfg)
    if args.cmd == "chat":
        return cmd_chat(cfg, args.prompt)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
