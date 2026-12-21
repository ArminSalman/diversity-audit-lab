"""Benchmark DINOv2 extraction and LPIPS on complete pilot groups, avoiding repeated loads."""
import csv
import itertools
import json
from pathlib import Path
from time import perf_counter
import torch
import lpips
from PIL import Image
from torchvision import transforms as T
from transformers import Dinov2Model

root = Path(__file__).resolve().parent
device = "cuda"
prep = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224), T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])
dirs = sorted((root/"gpu_pilot").glob("*/measurements.csv"))
groups = []
for record in dirs:
    with record.open(newline="", encoding="utf-8") as handle:
        jobs = list(csv.DictReader(handle))
    for (rep, prompt), rows in itertools.groupby(jobs, lambda r:(r["repetition"],r["prompt_id"])):
        rows=list(rows)
        if len(rows)==9:
            groups.append([record.parent/"images"/r["filename"] for r in rows])
            if len(groups)>=12:
                break
    if len(groups)>=12:
        break
assert len(groups)>=3
model=Dinov2Model.from_pretrained(root/"dino", local_files_only=True).to(device).eval()
def sync():torch.cuda.synchronize()
with torch.inference_mode():
    model(prep(Image.open(groups[0][0]).convert("RGB")).unsqueeze(0).to(device))
    sync()
    start=perf_counter()
    for group in groups:
        x=torch.stack([prep(Image.open(path).convert("RGB")) for path in group]).to(device)
        model(x)
    sync()
    dino=(perf_counter()-start)/(len(groups)*9)
del model
torch.cuda.empty_cache()
net=lpips.LPIPS(net="alex",version="0.1").to(device).eval()
with torch.inference_mode():
    t=T.ToTensor()(Image.open(groups[0][0]).convert("RGB")).unsqueeze(0).to(device)*2-1
    net(t,t)
    sync()
    start=perf_counter()
    for group in groups:
        x=torch.stack([T.ToTensor()(Image.open(path).convert("RGB")) for path in group]).to(device)*2-1
        pairs=list(itertools.combinations(range(9),2))
        for offset in range(0,len(pairs),4):
            a,b=zip(*pairs[offset:offset+4])
            net(x[list(a)],x[list(b)])
    sync()
    lp=(perf_counter()-start)/(len(groups)*36)
result={"groups":len(groups),"dino_seconds_per_image":dino,"lpips_seconds_per_pair":lp}
(root/"gpu_pilot"/"feature_benchmark.json").write_text(json.dumps(result,indent=2))
print(result)
