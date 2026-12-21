"""Summarize measured end-to-end generation costs and audit the pilot coverage."""
import csv
import json
import statistics
from pathlib import Path

def summarize(root):
    results = []
    for directory in sorted(root.iterdir()):
        path = directory / "measurements.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len({r["filename"] for r in rows})
        assert all((directory/"images"/r["filename"]).is_file() for r in rows)
        timed = [r for r in rows if r["first_image"] == "False"]
        if not timed:
            continue
        inference = [float(r["inference_seconds"]) for r in timed]
        total = [float(r["inference_seconds"])+float(r["save_seconds"]) for r in timed]
        results.append(dict(model=rows[0]["model"],steps=int(rows[0]["steps"]),completed=len(rows),
            inference_median=statistics.median(inference),e2e_mean=statistics.mean(total),
            vram_peak=max(float(r["peak_allocated_mib"]) for r in rows),
            max_temp=max(int(r["gpu_status"].split(",")[0]) for r in rows),
            png_bytes=sum(int(r["png_bytes"]) for r in rows),
            measured_seconds=sum(float(r["inference_seconds"])+float(r["save_seconds"]) for r in rows)))
    return results

if __name__ == "__main__":
    root = Path(__file__).resolve().parent/"gpu_pilot"
    results = summarize(root)
    if not results:
        raise SystemExit("No timed results yet")
    (root/"summary.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    if len(results)==6 and all(r["completed"]==540 for r in results):
        print("Full pilot complete; main inference + PNG saving projection:",
            {count:sum(r["e2e_mean"] for r in results)*count*9*3/3600 for count in (300,150)})
