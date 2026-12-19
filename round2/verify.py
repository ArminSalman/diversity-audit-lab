from audit_round2 import *
a=np.load('features.npz')
names=list(a['names'])
assert set(names)==set(imgs)
x=a['features'].astype(float)
x/=np.linalg.norm(x,axis=1,keepdims=True)
s=float(a['sigma'])
L=a['lpips_within_blocks']
result=[]
for factor in [.5,1.,2.]:
 for r in csv.DictReader(open('metrics.csv')):
  p,k,step=r['prompt'],int(r['copies']),int(r['steps'])
  fs=[v['source_filename'] for v in m if v['prompt_id']==p and int(v['copies'])==k] if step==25 else [f for f in names if plan[f]['prompt_id']==p and int(plan[f]['steps'])==step]
  assert len(fs)==9
  ids=[names.index(f) for f in fs]
  y=x[ids]
  M=np.exp(-np.sum((y[:,None]-y[None,:])**2,axis=-1)/(2*(s*factor)**2))/9
  ev=np.linalg.eigvalsh(M)
  ev=ev[ev>1e-12]
  v=np.exp(-ev@np.log(ev))/9
  lp=L[np.ix_(ids,ids)].sum()/72
  if factor==1:assert abs(v-float(r['vendi9']))<1e-7 and abs(lp-float(r['lpips']))<1e-7
  result.append([factor,p,step,k,v,lp])
 for step in [25,1,4]:
  vals=[np.mean([r[4] for r in result if r[0]==factor and r[2]==step and r[3]==k]) for k in ([0,1,3,5,7,8] if step==25 else [0])]
  print(factor,step,np.round(vals,6))
with open('sensitivity.csv','w',newline='') as f:csv.writer(f).writerows([['scale','prompt','steps','copies','vendi9','lpips']]+result)
