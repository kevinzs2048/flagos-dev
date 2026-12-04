"""Resumable multi-CDN parallel Range downloader for Qwen3.6-35B-A3B-UD-Q4_K_S.gguf."""
import json
import queue
import threading
import time
import urllib.request
from pathlib import Path

OUT = Path(r"C:\Users\hj\fm-v81\models\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
STATE = OUT.with_suffix(".gguf.dlstate.json")
PROXY = "http://127.0.0.1:7890"
CHUNK = 32 * 1024 * 1024  # 32 MB chunks

SOURCES = [
    ("hf_proxy", "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf", PROXY, 10),
    ("modelscope", "https://modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/master/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf", None, 6),
    ("hf_mirror", "https://hf-mirror.com/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf", None, 4),
]


def make_opener(proxy):
    if proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_total_size(url, proxy):
    op = make_opener(proxy)
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "curl/8.0"})
    with op.open(req, timeout=30) as r:
        cr = r.headers.get("Content-Range", "")
        if "/" in cr:
            return int(cr.split("/")[-1])
        return int(r.headers["Content-Length"])


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    total = get_total_size(SOURCES[0][1], SOURCES[0][2])
    n_chunks = (total + CHUNK - 1) // CHUNK
    done = set()
    if STATE.exists() and OUT.exists() and OUT.stat().st_size == total:
        try:
            st = json.loads(STATE.read_text())
            if st.get("total") == total and st.get("chunk") == CHUNK:
                done = set(st.get("done", []))
        except Exception:
            pass
    else:
        with open(OUT, "wb") as f:
            f.seek(total - 1)
            f.write(b"\0")

    print(f"Total={total/1e9:.2f} GB, chunks={n_chunks}, already_done={len(done)}, multi-CDN workers=20", flush=True)
    q = queue.Queue()
    for i in range(n_chunks):
        if i not in done:
            q.put(i)

    lock = threading.Lock()
    bytes_this_run = [0]
    by_src = {s[0]: 0 for s in SOURCES}
    t0 = time.perf_counter()
    last_print = [t0]

    def save_state():
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"total": total, "chunk": CHUNK, "done": sorted(done)}))
        tmp.replace(STATE)

    def worker(src_name, url, proxy):
        op = make_opener(proxy)
        while True:
            try:
                idx = q.get_nowait()
            except queue.Empty:
                return
            start = idx * CHUNK
            end = min(total - 1, start + CHUNK - 1)
            expected = end - start + 1
            ok = False
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "curl/8.0"})
                buf = bytearray()
                with op.open(req, timeout=45) as r:
                    while len(buf) < expected:
                        part = r.read(min(1024 * 1024, expected - len(buf)))
                        if not part:
                            break
                        buf.extend(part)
                if len(buf) == expected:
                    with open(OUT, "r+b") as f:
                        f.seek(start)
                        f.write(buf)
                    ok = True
            except Exception:
                pass
            if ok:
                with lock:
                    done.add(idx)
                    bytes_this_run[0] += expected
                    by_src[src_name] += expected
                    now = time.perf_counter()
                    if len(done) % 4 == 0 or now - last_print[0] >= 15.0 or len(done) == n_chunks:
                        save_state()
                        dt = max(now - t0, 1e-3)
                        spd = bytes_this_run[0] / dt / 1e6
                        pct = 100.0 * len(done) / n_chunks
                        rem_mb = (n_chunks - len(done)) * CHUNK / 1e6
                        eta_m = (rem_mb / spd / 60.0) if spd > 0.1 else 999.0
                        src_str = " ".join(f"{k}={v/dt/1e6:.1f}" for k, v in by_src.items())
                        print(
                            f"  [{len(done):3d}/{n_chunks}] {pct:5.1f}% | total={spd:5.1f} MB/s ({src_str}) | ETA={eta_m:4.1f} min",
                            flush=True,
                        )
                        last_print[0] = now
                q.task_done()
            else:
                q.put(idx)
                q.task_done()
                time.sleep(2.0)

    threads = []
    for src_name, url, proxy, n_w in SOURCES:
        for _ in range(n_w):
            t = threading.Thread(target=worker, args=(src_name, url, proxy), daemon=True)
            t.start()
            threads.append(t)
    for t in threads:
        t.join()

    save_state()
    if len(done) == n_chunks:
        STATE.unlink(missing_ok=True)
        print(f"DONE! {OUT} ({OUT.stat().st_size/1e9:.2f} GB) in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
