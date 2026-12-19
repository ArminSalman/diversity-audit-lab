from pathlib import Path
import hashlib,subprocess,sys
def get(repo,rev,source,destination):
 p=Path(destination)/source
 p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  subprocess.run(['curl','-fL','--retry','2',f'https://huggingface.co/{repo}/resolve/{rev}/{source}','-o',str(p)],check=True)
 return p
if __name__=='__main__':
 for file in ('config.json','preprocessor_config.json','model.safetensors'):
  get('facebook/dinov2-base','f9e44c814b77203eaa57a6bdbbd535f21ede1415',file,'dino')
 if '--smoke' in sys.argv:
  for file in Path('files.txt').read_text().splitlines():
   get('stable-diffusion-v1-5/stable-diffusion-v1-5','451f4fe16113bff5a5d2269ed5ad43b0592e9a14',file,'sd15')
  get('latent-consistency/lcm-lora-sdv1-5','cf2fced511dbe7e26c8d1d397e728fbab875db4b','pytorch_lora_weights.safetensors','lora')
 for line in Path('weights.sha256').read_text().splitlines():
  digest,file=line.split('  ')
  if file.startswith('dino/') or '--smoke' in sys.argv:
   with open(file,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,file
