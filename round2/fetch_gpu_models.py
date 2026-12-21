"""Fetch the exact snapshots used by the completed GPU pilot and verify weight SHA-256."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

root=Path(__file__).resolve().parent
models=[
("sd15","stable-diffusion-v1-5/stable-diffusion-v1-5","451f4fe16113bff5a5d2269ed5ad43b0592e9a14"),
("sd21","sd2-community/stable-diffusion-2-1-base","4e63672c03103b6c636b8fb4119ba982469b2955"),
("turbo","stabilityai/sd-turbo","b261bac6fd2cf515557d5d0707481eafa0485ec2"),
("lora","latent-consistency/lcm-lora-sdv1-5","cf2fced511dbe7e26c8d1d397e728fbab875db4b"),
("dino","facebook/dinov2-base","f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
]
patterns=["model_index.json","scheduler/*","tokenizer/*","*/config.json","*/*.fp16.safetensors","feature_extractor/*"]
for path,repo,revision in models:
    match = ["pytorch_lora_weights.safetensors"] if path=="lora" else ["config.json","preprocessor_config.json","model.safetensors"] if path=="dino" else patterns
    snapshot_download(repo_id=repo,revision=revision,local_dir=root/path,allow_patterns=match,max_workers=3)
for info in json.loads((root/"gpu_weight_verification.json").read_text(encoding="utf-8-sig")):
    with (root/info["file"]).open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=info["published_sha256"]:
        raise RuntimeError(f"SHA-256 mismatch: {info['file']}")
print("All verified weights match")
