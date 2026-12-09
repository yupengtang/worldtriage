#!/usr/bin/env python3
"""Parallel chunked downloader for EPIC-KITCHENS-100 videos.

data.bris.ac.uk throttles per connection (~1.3 MB/s) and resets long
transfers, so each file is fetched as many HTTP range chunks by a shared
thread pool, written in place at the correct offset, and verified against
the official md5 list. Fully resumable via per-file sidecar progress files.

Usage:
  python epic_parallel_download.py --out DIR [--workers 48] [--participants P01,P02]
"""
import argparse
import csv
import hashlib
import json
import os
import re
import threading
import time
import urllib.request

ANNO = os.environ.get("EPIC_ANNOTATIONS", "third_party/epic-kitchens-100-annotations")
DLD = os.path.join(os.environ.get("EPIC_DOWNLOAD_SCRIPTS", "third_party/epic-kitchens-download-scripts"), "data")

EPIC55 = "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d"
EPIC100 = "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m"
CHUNK = 8 * 1024 * 1024
RETRIES = 8


def load_videos():
    videos = {}
    with open(os.path.join(ANNO, "EPIC_100_video_info.csv")) as f:
        for row in csv.DictReader(f):
            videos[row["video_id"]] = float(row["duration"])
    splits55 = {}
    with open(os.path.join(DLD, "epic_55_splits.csv")) as f:
        for row in csv.DictReader(f):
            splits55[row["video_id"]] = row["split"]
    md5s = {}
    with open(os.path.join(DLD, "md5.csv")) as f:
        for row in csv.DictReader(f):
            m = re.match(r"(?:videos/(train|test)/(P\d+)|(P\d+)/videos)/(P\d+_\d+)\.MP4$",
                         row["file_remote_path"])
            if m:
                md5s[m.group(4)] = row["md5"]
    out = []
    for vid, dur in sorted(videos.items()):
        pid, num = vid.split("_")
        if int(num) <= 100:
            split = splits55.get(vid, "train")
            url = f"{EPIC55}/videos/{split}/{pid}/{vid}.MP4"
        else:
            url = f"{EPIC100}/{pid}/videos/{vid}.MP4"
        out.append({"video_id": vid, "pid": pid, "url": url,
                    "md5": md5s.get(vid), "duration": dur})
    return out


def head_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range_to_file(url, dest, start, end, stats, timeout=600):
    """Stream one range directly into dest at the right offset (no buffering)."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    written = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "r+b") as f:
        f.seek(start)
        t0 = time.time()
        while True:
            data = r.read(1024 * 256)
            if not data:
                break
            f.write(data)
            written += len(data)
            stats.add(len(data))
            if time.time() - t0 > timeout:
                raise TimeoutError("chunk stalled")
    if written != end - start + 1:
        raise IOError(f"short read {written} != {end - start + 1}")


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.bytes = 0
        self.t0 = time.time()

    def add(self, n):
        with self.lock:
            self.bytes += n

    def rate(self):
        return self.bytes / max(time.time() - self.t0, 1)


def download_file(item, out_dir, pool, stats):
    vid = item["video_id"]
    dest = os.path.join(out_dir, item["pid"], f"{vid}.MP4")
    prog_path = dest + ".progress"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and not os.path.exists(prog_path):
        return "done-already"

    size = head_size(item["url"])
    nchunks = (size + CHUNK - 1) // CHUNK
    done = set()
    if os.path.exists(prog_path):
        with open(prog_path) as f:
            saved = json.load(f)
        if saved.get("size") == size:
            done = set(saved.get("done", []))
    if not os.path.exists(dest) or os.path.getsize(dest) != size:
        with open(dest, "wb") as f:
            f.truncate(size)
        done = set()
        # Sidecar goes down before any chunk so a killed run never leaves a
        # full-size zero file that looks complete.
        with open(prog_path, "w") as f:
            json.dump({"size": size, "done": []}, f)

    prog_lock = threading.Lock()
    errors = []

    def work(ci):
        start, end = ci * CHUNK, min((ci + 1) * CHUNK, size) - 1
        for attempt in range(RETRIES):
            try:
                fetch_range_to_file(item["url"], dest, start, end, stats)
                with prog_lock:
                    done.add(ci)
                    tmp = prog_path + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump({"size": size, "done": sorted(done)}, f)
                    os.replace(tmp, prog_path)
                return
            except Exception as e:
                time.sleep(min(2 ** attempt, 30))
        errors.append(ci)

    todo = [ci for ci in range(nchunks) if ci not in done]
    if todo:
        futs = [pool.submit(work, ci) for ci in todo]
        for f in futs:
            f.result()
    if errors:
        return f"FAILED chunks {errors[:5]}..."

    if item["md5"]:
        h = hashlib.md5()
        with open(dest, "rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""):
                h.update(blk)
        if h.hexdigest() != item["md5"]:
            os.remove(dest)
            os.remove(prog_path)
            return "MD5-MISMATCH-removed"
    os.remove(prog_path)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--participants", default="")
    ap.add_argument("--priority", default="P01,P02,P03,P04")
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor
    videos = load_videos()
    if args.participants:
        keep = set(args.participants.split(","))
        videos = [v for v in videos if v["pid"] in keep]
    prio = args.priority.split(",")
    videos.sort(key=lambda v: (prio.index(v["pid"]) if v["pid"] in prio else 999,
                               v["video_id"]))

    stats = Stats()

    def heartbeat():
        while True:
            time.sleep(60)
            print(f"HEARTBEAT agg {stats.rate()/1e6:.1f} MB/s "
                  f"total {stats.bytes/1e9:.1f} GB", flush=True)
    threading.Thread(target=heartbeat, daemon=True).start()
    pool = ThreadPoolExecutor(max_workers=args.workers)
    total = len(videos)
    for i, item in enumerate(videos):
        t0 = time.time()
        try:
            status = download_file(item, args.out, pool, stats)
        except Exception as e:
            status = f"ERROR {type(e).__name__}: {e}"
        print(f"[{i+1}/{total}] {item['video_id']} {status} "
              f"({time.time()-t0:.0f}s, agg {stats.rate()/1e6:.1f} MB/s)",
              flush=True)
    pool.shutdown()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
