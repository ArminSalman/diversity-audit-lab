import torch, json
from diffusers import StableDiffusionPipeline, LCMScheduler,DPMSolverMultistepScheduler
torch.set_num_threads(5)
pipe=StableDiffusionPipeline.from_pretrained('sd15',variant='fp16',torch_dtype=torch.float32,local_files_only=True,safety_checker=None,feature_extractor=None)
config=pipe.scheduler.config
pipe.scheduler=DPMSolverMultistepScheduler.from_config(config,algorithm_type='dpmsolver++',solver_order=2)
for n in [25,2,4]:
 if n==2:
  pipe.load_lora_weights('lora',weight_name='pytorch_lora_weights.safetensors',local_files_only=True)
  pipe.scheduler=LCMScheduler.from_config(config)
 im=pipe('Cat staring at the screen of an open laptop.',generator=torch.Generator().manual_seed(4117018078335308598),num_inference_steps=n,guidance_scale=7.5 if n==25 else 1.,height=512,width=512).images[0]
 assert im.size==(512,512) and im.getextrema()[0][1]>im.getextrema()[0][0]
 im.save(f'smoke{n}.png')
 print('PASS',n,flush=True)
