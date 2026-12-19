from audit_round2 import *
import torch,lpips,torchvision,transformers
from torchvision import transforms as T
from transformers import Dinov2Model
torch.set_num_threads(5)
names=list(imgs)
idx={f:i for i,f in enumerate(names)}
model=Dinov2Model.from_pretrained('dino').eval()
prep=T.Compose([T.Resize(256,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(224),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
with torch.inference_mode():
 X=torch.stack([prep(Image.fromarray(imgs[f])) for f in names])
 F=torch.cat([model(x).last_hidden_state[:,0] for x in X.split(6)])
 D=torch.cdist(torch.nn.functional.normalize(F.double()),torch.nn.functional.normalize(F.double())).numpy()
 np.fill_diagonal(D,0)
 pairs=list(itertools.combinations(range(9),2))
 sigma=np.median([D[i+a,i+b] for i in range(0,27,9) for a,b in pairs])
 print('sigma',sigma,flush=True)
 kernel=np.exp(-D**2/(2*sigma**2))
 net=lpips.LPIPS(net='alex',version='0.1').eval()
 L=np.zeros_like(D)
 for i in range(0,81,9):
  ids=list(range(i,i+9))
  assert len({(plan[names[j]]['prompt_id'],plan[names[j]]['model'],plan[names[j]]['steps']) for j in ids})==1
  x=torch.stack([T.ToTensor()(imgs[names[j]]) for j in ids])*2-1
  for t in range(0,36,4):
   ab=pairs[t:t+4]
   a,b=zip(*ab)
   vals=net(x[list(a)],x[list(b)]).flatten().tolist()
   for (j,k),v in zip(ab,vals):L[i+j,i+k]=L[i+k,i+j]=v
  print('processed',i+9,flush=True)
 assert net(x[:1],x[:1]).item()==0
def score(ids):
 ev=np.linalg.eigvalsh(kernel[np.ix_(ids,ids)]/9)
 ev=ev[ev>1e-12]
 return np.exp(-(ev*np.log(ev)).sum())/9,np.mean([L[ids[a],ids[b]] for a,b in pairs])
res=[]
for p,k,*_ in out:
 ids=[idx[x['source_filename']] for x in m if x['prompt_id']==p and int(x['copies'])==k]
 res.append(['sd21',25,p,k,*score(ids)])
for i in range(27,81,9):
 r=plan[names[i]]
 res.append(['turbo',int(r['steps']),r['prompt_id'],0,*score(list(range(i,i+9)))])
with open('metrics.csv','w',newline='') as f:csv.writer(f).writerows([['model','steps','prompt','copies','vendi9','lpips']]+res)
np.savez('features.npz',names=names,features=F.numpy(),sigma=sigma,lpips_within_blocks=L)
for step in [25,1,4]:
 for k in ([0,1,3,5,7,8] if step==25 else [0]):
  print(step,k,np.mean([r[-2:] for r in res if r[1]==step and r[3]==k],axis=0))
