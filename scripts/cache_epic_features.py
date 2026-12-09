#!/usr/bin/env python3
"""Streaming download->encode->delete pipeline for one participant shard.

Runs on a GPU node. Videos are staged on node-local disk ($TMPDIR), encoded
into per-video parquet event tables on shared storage, then deleted. A
prefetch thread downloads video i+1 while video i is being encoded, so the
per-node HTTP throttle and the GPU overlap.

  python scripts/cache_epic_features.py --participants P01,P02 --out CACHE_DIR
"""
import argparse
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from epic_download import Stats, download_file, load_videos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--staging", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--min-free-gb", type=float, default=30.0)
    ap.add_argument("--reverse", action="store_true",
                    help="process videos in reverse order (meet-in-the-middle helper)")
    args = ap.parse_args()

    keep = set(args.participants.split(","))
    todo = [v for v in load_videos() if v["pid"] in keep
            and not os.path.exists(os.path.join(args.out, f"{v['video_id']}.parquet"))]
    todo.sort(key=lambda v: v["video_id"], reverse=args.reverse)
    print(f"shard {args.participants}: {len(todo)} videos to process", flush=True)
    if not todo:
        print("TASK_DONE", flush=True)
        return

    staging = os.path.join(args.staging, "worldtriage_stage")
    os.makedirs(staging, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    stats = Stats()
    ready, failed = {}, set()
    lock = threading.Lock()

    def fetch(item):
        vid = item["video_id"]
        if os.path.exists(os.path.join(args.out, f"{vid}.parquet")):
            print(f"DL {vid} skip-cached-elsewhere", flush=True)
            with lock:
                failed.add(vid)  # not ours to encode
            return
        while shutil.disk_usage(staging).free < args.min_free_gb * 1e9:
            time.sleep(30)
        try:
            status = download_file(item, staging, pool, stats)
        except Exception as e:
            status = f"ERROR {e}"
        with lock:
            if status in ("ok", "done-already"):
                ready[vid] = os.path.join(staging, item["pid"], f"{vid}.MP4")
            else:
                failed.add(vid)
        print(f"DL {vid} {status} agg={stats.rate()/1e6:.1f}MB/s", flush=True)

    # sequential prefetcher: keep <=2 downloaded-but-unencoded videos on disk
    def prefetcher():
        for item in todo:
            while len(ready) >= 2:
                time.sleep(10)
            fetch(item)

    threading.Thread(target=prefetcher, daemon=True).start()

    import torch  # heavy imports after thread start so downloads begin at once
    from cache_embeddings import Encoders, encode_video
    enc = Encoders("cuda" if torch.cuda.is_available() else "cpu")

    done = 0
    while done < len(todo):
        pending = [v["video_id"] for v in todo
                   if v["video_id"] not in failed and v["video_id"] not in ready]
        with lock:
            if not ready:
                if not pending:
                    break
                time.sleep(15)
                continue
            vid, path = sorted(ready.items())[0]
            del ready[vid]
        t0 = time.time()
        try:
            if os.path.exists(os.path.join(args.out, f"{vid}.parquet")):
                raise FileExistsError("cached elsewhere")
            n = encode_video(path, vid, enc, args.out, staging)
            print(f"ENC {vid} ok {n} events {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"ENC {vid} ERROR {type(e).__name__}: {e}", flush=True)
        finally:
            if os.path.exists(path):
                os.remove(path)
        done += 1
    print(f"TASK_DONE failed={sorted(failed)}", flush=True)


if __name__ == "__main__":
    main()
