"""Validate completed pilot and produce the final cost decision from measured logs."""
import csv, json, statistics, hashlib
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parent
pilot=root/"gpu_pilot"
manifest=root/"plans/coco-val2017-300/pilot.csv"
with manifest.open(newline="",encoding="utf-8-sig") as f:
    planned={r["filename"]:r for r in csv.DictReader(f)}
rows=[]
names=set()
image_hashes=[]
for file in sorted(pilot.glob("*/measurements.csv")):
    with file.open(newline="",encoding="utf-8") as f:
        records=list(csv.DictReader(f))
    paths=set(p.name for p in (file.parent/"images").glob("*.png"))
    assert len(records)==len(paths)==540,(file,len(records),len(paths))
    assert paths=={r["filename"] for r in records}
    for r in records:
        name=r["filename"]
        assert name not in names
        names.add(name)
        for key,value in planned[name].items():
            assert r[key]==value,(name,key)
        assert int(r["denoiser_calls"])==int(r["steps"])
        with Image.open(file.parent/"images"/name) as im:
            assert im.size==(512,512)
            im.verify()
        with (file.parent/"images"/name).open("rb") as image_file:
            image_hashes.append((name, hashlib.file_digest(image_file,"sha256").hexdigest()))
    meta=json.loads((file.parent/"run.json").read_text())
    assert meta["manifest_sha256"]==hashlib.sha256(manifest.read_bytes()).hexdigest()
    timed=[r for r in records if r["first_image"]=="False"]
    total=[float(r["inference_seconds"])+float(r["save_seconds"]) for r in timed]
    inference=[float(r["inference_seconds"]) for r in timed]
    q=statistics.quantiles(inference,method="inclusive")
    rows.append(dict(model=records[0]["model"],steps=int(records[0]["steps"]),n=540,n_timed=len(timed),
        median_inference=statistics.median(inference),q1=q[0],q3=q[2],mean_inference=statistics.mean(inference),
        mean_save=statistics.mean(float(r["save_seconds"]) for r in timed),mean_e2e=statistics.mean(total),
        peak_allocated_mib=max(float(r["peak_allocated_mib"]) for r in records),
        peak_reserved_mib=max(float(r["peak_reserved_mib"]) for r in records),
        peak_temp=max(int(r["gpu_status"].split(",")[0]) for r in records),
        stored_png_bytes=sum(int(r["png_bytes"]) for r in records),
        actual_gpu_seconds=sum(float(r["inference_seconds"])+float(r["save_seconds"]) for r in records)))
assert names==set(planned) and len(rows)==6
with (pilot/"png_sha256.csv").open("w", newline="") as f:
    writer=csv.writer(f); writer.writerow(["filename","sha256"]);writer.writerows(sorted(image_hashes))
weights=json.loads((root/"gpu_weight_verification.json").read_text(encoding="utf-8-sig"))
assert len(weights)==11 and all(r["match"] for r in weights)
with (pilot/"verified_summary.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
benchmark=json.loads((pilot/"feature_benchmark.json").read_text())
pilot_hours=sum(r["actual_gpu_seconds"] for r in rows)/3600
projections={}
for prompts in (300,150):
    n=prompts*9*3*6
    generation=sum(r["mean_e2e"] for r in rows)*prompts*9*3/3600
    dino_time=(n+5000+24*prompts*2*3)*benchmark["dino_seconds_per_image"]/3600
    # Upper bound: compute every original pair and all near-duplicate group pairs independently.
    lpips_time=(prompts*3*6*36+prompts*3*2*5*36)*benchmark["lpips_seconds_per_pair"]/3600
    metric_budget=max(20,dino_time+lpips_time)
    projections[str(prompts)]=dict(main_generation_hours=generation,dino_hours=dino_time,
         lpips_hours=lpips_time,metric_budget_hours=metric_budget,total_hours=1.2*(pilot_hours+generation+metric_budget),
         projected_png_bytes=sum(r["stored_png_bytes"] for r in rows)*prompts/20)
decision=300 if projections["300"]["total_hours"]<=119.1 else 150 if projections["150"]["total_hours"]<=119.1 else None
out=dict(pilot_hours=pilot_hours,benchmark=benchmark,projections=projections,selected_prompts=decision,
         total_images=len(names),metric_budget_method="20 h original reserve or measured DINO+LPIPS projection, whichever is larger. Remaining global metrics are not timed.")
(pilot/"budget.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))

