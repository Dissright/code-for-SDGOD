import csv,sys
for tag,fn in [('detectors','gift-base'),('branches','gift-off gift-rot gift-diag rot-off diag-off interaction')]:
 try:rs=list(csv.DictReader(open(tag+'.csv')))
 except FileNotFoundError:continue
 for name in fn.split():
  for m in ['AP50','best_iou_x100','class_top1','bg_outranks','chosen_iou_x100']:
   xs=[r for r in rs if r['test']==name and r['metric']==m]
   if not xs or (m!='AP50' and name in ('rot-off','diag-off','interaction')):continue
   print(name,m,' '.join('%.2f'%float(r['point']) for r in xs[:3]),'avgchange',' '.join('%.2f'%float(xs[-1][k]) for k in ['point','lo','hi']))
