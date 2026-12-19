import csv
from PIL import Image,ImageDraw,ImageFont
a=list(csv.DictReader(open('metrics.csv')))[:18]
im=Image.new('RGB',(1800,575),'white')
d=ImageDraw.Draw(im)
def txt(x,y,v,size=32,anchor='mm'):
 d.text((x,y),v,font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size),fill='#182f43',anchor=anchor)
for i,(key,label) in enumerate([('vendi9','DINOv2 Vendi / 9'),('lpips','Mean LPIPS')]):
 x=110+900*i
 txt(x,38,label,39,'lm')
 for j in range(4):
  y=448-j*116
  d.line((x,y,x+712,y),fill='#c9d5db',width=3)
  txt(x-15,y,f'{j*.3:.1f}',30,'rm')
 for j,col in enumerate(['#156381','#bd591d','#35806e']):
  pts=[]
  for r in a[6*j:6*j+6]:
   u=x+89*int(r['copies']);v=448-116*float(r[key])/.3
   pts.append((u,v))
   if j==0:txt(u,482,r['copies'])
  d.line(pts,col,6)
  for u,v in pts:d.ellipse((u-8,v-8,u+8,v+8),fill=col)
  if i==0:
   u=390+j*410
   d.line((u,550,u+65,550),col,7);txt(u+82,550,'ID '+a[6*j]['prompt'],31,'lm')
im.save('response.png')
