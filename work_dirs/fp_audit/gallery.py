"""Render annotated prediction crops and a local case gallery from saved audit rows."""
import csv
import html
import json
import os
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
COLORS = {'person':'#ef5050','truck':'#ef5050','gt':'#44dd8a','ignored':'#ffca5a'}


def crop_card(r):
    with Image.open(ROOT/r['path']) as f:
        img=f.convert('RGB')
    x1,y1,x2,y2 = json.loads(r['box'])
    gt=json.loads(r['gt_box'])
    x=(x1+x2)/2
    y=(y1+y2)/2
    width=max(78,(x2-x1)*2.5,(y2-y1)*2.6)
    height=width*190/256
    crop=(round(x-width/2),round(y-height/2),round(x+width/2),round(y+height/2))
    panel=Image.new('RGB',(256,234),'#171e25')
    thumb=img.crop(crop).resize((256,190),Image.Resampling.BILINEAR)
    panel.paste(thumb)
    d=ImageDraw.Draw(panel)
    def paint(box,color):
        sx,sy=256/(crop[2]-crop[0]),190/(crop[3]-crop[1])
        box=((box[0]-crop[0])*sx,(box[1]-crop[1])*sy,
             (box[2]-crop[0])*sx,(box[3]-crop[1])*sy)
        if box[0]>=256 or box[1]>=190 or box[2]<0 or box[3]<0:
            return
        d.rectangle((max(0,box[0]),max(0,box[1]),min(255,box[2]),min(189,box[3])),
                    outline=color,width=2)
    paint((x1,y1,x2,y2),COLORS[r['case']])
    if gt and float(r['gt_iou'])>.015:
        paint(gt,COLORS['ignored' if r['gt_ignored']=='True' else 'gt'])
    text=f"#{r['type_rank']} {r['case']} {float(r['score']):.3f} | other {float(r['other_score']):.3f}"
    d.text((6,192),text,font=FONT,fill='white')
    text=f"GT {r['gt_class'] or '-'}{' (ignored)' if r['gt_ignored']=='True' else ''} | IoU {float(r['gt_iou']):.2f}"
    d.text((6,211),text,font=FONT,fill='#dce6ed')
    return panel


def main():
    with (OUT/'examples.csv').open() as f:
        rows=list(csv.DictReader(f))
    dest=OUT/'plates'
    dest.mkdir(exist_ok=True)
    groups=defaultdict(list)
    for row in rows:
        groups[row['model'],row['case'],row['domain']].append(row)

    sections=[]
    for model,case,domain in sorted(groups,key=lambda g: (g[0]!='gift',g[1],g[2])):
        rr=groups[model,case,domain]
        plate=Image.new('RGB',(1024,234*((len(rr)+3)//4)),'#101820')
        base=f'{model}_{case}_{domain}'
        links=[]
        for n,r in enumerate(rr):
            tile=crop_card(r)
            plate.paste(tile,((n%4)*256,(n//4)*234))
            rel=html.escape(os.path.relpath(ROOT/r['path'],OUT),quote=True)
            links.append(f'<li><a href="{rel}">#{html.escape(r["type_rank"])} 原图</a>'
                         f'　分数 {float(r["score"]):.3f}　类别排名 {r["class_rank"]}'
                         f'　匹配 {html.escape(r["gt_class"])}　真实类别最高分 {float(r["correct_class_score"]):.3f}</li>')
        plate.save(dest/f'{base}.jpg',quality=90)
        heading=html.escape(f'{model} / {case} / {domain}')
        sections.append(f'<details {"open" if model=="gift" else ""}><summary>{heading}</summary>'
                        f'<img src="plates/{base}.jpg" alt="{heading}"><ol>{"".join(links)}</ol></details>')

    page="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>GIFT 高分误检核查</title>
<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px}
img{width:100%;display:block;margin:12px 0}summary{font-weight:700;cursor:pointer;padding:12px 0}li{margin:5px 0}</style>
<h1>GIFT 与冻结基线的高分误检</h1>
<p>每域、每模型、每类取分数最高的 12 个不同图像。红框为预测，绿框为重叠有效标注，黄框为忽略标注。Other 是另一模型在同图与红框 IoU ≥ 0.5 的同类预测最高分。GT 为关联标注，低 IoU 时仅用于定位附近对象。</p>
"""
    (OUT/'gallery.html').write_text(page+''.join(sections)+'</html>',encoding='utf-8')


if __name__=='__main__':
    main()
