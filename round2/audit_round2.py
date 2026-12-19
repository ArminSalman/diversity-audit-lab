import csv,io,json,zipfile,glob,itertools,statistics as st,sys
from PIL import Image
import numpy as np
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else glob.glob('../*Round_1*.zip')[0])
def rows(n):return list(csv.DictReader(io.StringIO(z.read(n).decode('utf8'))))
d='data/pilot/'
plan={r['filename']:r for r in rows('data/plans/coco-val2017-300/pilot.csv')}
assert len(plan)==3240
excluded={x['filename'] for x in json.loads(z.read(d+'sd21-timing-notes.json'))['excluded_from_timing']}
imgs={}
timings=[]
for c in ['sd21-25steps','turbo-1step','turbo-4steps']:
 a=rows(d+c+'/measurements.csv')
 assert len(a)==27
 for r in a:
  f=r['filename']
  assert all(r[k]==v for k,v in plan[f].items())
  im=Image.open(io.BytesIO(z.read(d+c+'/images/'+f))).convert('RGB')
  assert im.size==(512,512)
  imgs[f]=np.array(im)
 b=[float(r['inference_seconds']) for r in a if r['first_image']=='False' and r['filename'] not in excluded]
 q=st.quantiles(b,method='inclusive')
 timings.append([c,len(b),q[0],st.median(b),q[2],max(float(r['peak_allocated_mib']) for r in a),max(float(r['peak_reserved_mib']) for r in a)])
 print(timings[-1])
assert len(imgs)==81
m=rows(d+'stage-a-exact/mapping.csv')
assert len(m)==162
out=[]
for r in rows(d+'stage-a-exact/summary.csv'):
 p,k=r['prompt_id'],int(r['copies'])
 group=[x for x in m if x['prompt_id']==p and int(x['copies'])==k]
 assert len(set(x['target_filename'] for x in group))==9
 a=[imgs[x['source_filename']] for x in group]
 u=len(set(x.tobytes() for x in a))
 assert u==int(r['unique_images'])==9-k
 dist=[np.abs(x.astype('int16')-y).mean()/255 for x,y in itertools.combinations(a,2)]
 assert dist.count(0)==k*(k+1)//2
 out.append([p,k,u,dist.count(0),float(st.mean(dist))])
assert len(out)==18
for k in sorted(set(x[1] for x in out)):
 v=[x[-1] for x in out if x[1]==k]
 print(k,min(v),st.mean(v),max(v))
print(set(x[0] for x in out))
for n,header,values in [('controls','prompt_id,copies,unique,identical_pairs,mean_rgb_mae',out),('timing','condition,n,q1,median,q3,allocated_mib,reserved_mib',timings)]:
 with open(n+'.csv','w',newline='') as f:csv.writer(f).writerows([header.split(',')]+values)
