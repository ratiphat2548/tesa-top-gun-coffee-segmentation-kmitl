"""Evaluate exported pixel masks against the supplied Day 3 polygon JSON. No training."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image

CLASSES = ['black','broken','good','husk','immature','parchment','shell']

def normalize(value):
    value = str(value).strip().lower()
    if value not in CLASSES:
        raise ValueError(f'Unknown class: {value}')
    return value

def raster(objects, shape):
    result = np.zeros(shape, dtype=np.uint16)
    classes = []
    if len(objects)>65535: raise ValueError('Too many objects')
    ids = [o['id'] for o in objects]
    if sorted(ids) != list(range(1,len(objects)+1)): raise ValueError('Invalid IDs')
    for obj in sorted(objects,key=lambda o:o['id']):
        points = np.asarray(obj['polygon'])
        if points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all():
            raise ValueError('Invalid polygon')
        if not np.equal(points,np.round(points)).all(): raise ValueError('Non-integer polygon')
        if np.any(points<0) or np.any(points[:,0]>=shape[1]) or np.any(points[:,1]>=shape[0]):
            raise ValueError('Polygon out of image bounds')
        binary = np.zeros(shape,np.uint8)
        cv2.fillPoly(binary,[points.astype(np.int32)],1)
        if not binary.any(): raise ValueError('Empty polygon')
        if np.any((result!=0)&(binary!=0)): raise ValueError('Overlapping polygons; inspect supplied labels')
        result[binary!=0]=obj['id']
        classes.append(normalize(obj['class']))
    return result, classes

def iou_matrix(pred,gt,p,g):
    pa=np.bincount(pred.ravel(),minlength=p+1)[1:p+1]
    ga=np.bincount(gt.ravel(),minlength=g+1)[1:g+1]
    inter=np.zeros((p,g),float)
    for k in range(p):
        inter[k]=np.bincount(gt[pred==k+1],minlength=g+1)[1:g+1]
    union=pa[:,None]+ga[None,:]-inter
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)

def matched_counts(iou, threshold, pc, gc, aware):
    p,g=iou.shape
    if not p or not g: return dict(tp=0,fp=p,fn=g)
    valid=iou>=threshold
    if aware:valid &= np.asarray(pc)[:,None]==np.asarray(gc)[None,:]
    priority=valid*(min(p,g)+1)+valid*iou
    rows,cols=linear_sum_assignment(-priority)
    tp=int(valid[rows,cols].sum())
    return dict(tp=tp,fp=p-tp,fn=g-tp)

def evaluate(images, labels, outputs):
    from .infer import read_rgb
    images,outputs=Path(images),Path(outputs)
    truth=json.loads(Path(labels).read_text(encoding='utf-8-sig'))
    predictions=json.loads((outputs/'predictions.json').read_text())
    def index(records):
        names=[r['image_name'] for r in records]
        if len(names)!=len(set(names)):raise ValueError('Duplicate image_name')
        return dict(zip(names,records))
    truth,predictions=index(truth),index(predictions)
    image_names={p.name for p in images.iterdir() if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png']}
    if set(truth)!=image_names or set(predictions)!=image_names:raise ValueError('Images / labels / predictions do not match')
    from collections import Counter
    confusion=Counter(); class_totals=Counter()
    rows=[]
    for name in sorted(truth):
        shape=read_rgb(images/name).shape[:2]
        gt,gc=raster(truth[name]['objects'],shape)
        expected,pc=raster(predictions[name]['objects'],shape)
        with Image.open(outputs/'seg_mask'/(Path(name).stem+'.png')) as im:pred=np.asarray(im)
        if pred.shape!=shape or pred.dtype.kind not in 'ui' or not np.array_equal(pred,expected):
            raise ValueError(f'PNG / polygon mismatch: {name}')
        iou=iou_matrix(pred,gt,len(pc),len(gc))
        pairs=linear_sum_assignment(-iou) if iou.size else ([],[])
        class_totals.update(gc)
        for pi,gi in zip(*pairs):
            if iou[pi,gi]>=.5:confusion[(gc[gi],pc[pi])]+=1
        denom=max(len(pc),len(gc))
        mean_iou=float(iou[pairs].sum()/denom) if denom else 1.
        row=dict(image_name=name,n_gt=len(gc),n_pred=len(pc),mean_iou_per_max_count=mean_iou)
        # This diagnostic count requires positive overlap; organizer pair rules may differ.
        row['count_positive_overlap_ratio']=float(np.count_nonzero(iou[pairs]>0)/denom) if denom else 1.
        for threshold in [.5,.95]:
            for aware in [False,True]:
                key=f'F1_IoU{threshold:.2f}_'+('class_aware' if aware else 'class_agnostic')
                row[key]=matched_counts(iou,threshold,pc,gc,aware)
        rows.append(row)
    summary=dict(images=len(rows),n_gt=sum(r['n_gt'] for r in rows),n_pred=sum(r['n_pred'] for r in rows),
        mean_iou_per_max_count=float(np.mean([r['mean_iou_per_max_count'] for r in rows])),
        count_positive_overlap_ratio=float(np.mean([r['count_positive_overlap_ratio'] for r in rows])))
    for key in rows[0]:
        if not key.startswith('F1_'):continue
        counts={k:sum(r[key][k] for r in rows) for k in ['tp','fp','fn']}
        d=2*counts['tp']+counts['fp']+counts['fn']
        counts['micro_f1']=2*counts['tp']/d if d else 1.
        summary[key]=counts
    report=dict(class_confusions=[dict(true=k[0],predicted=k[1],count=v) for k,v in confusion.most_common()],class_totals=dict(class_totals),summary=summary,images=rows,note='External labeled training-set diagnostic before fine-tuning; not hidden test. GT reconstructed from polygons. Counting uses positive-overlap matching, not a confirmed organizer evaluator. Colab timing is not Pi latency.')
    (outputs/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report

def predict(model,images,outputs,imgsz=640,conf=.25,roi='auto',device='cpu'):
    import time
    from .infer import read_rgb,roi_box,output_instances,check_output_folder
    images,outputs=Path(images),Path(outputs)
    check_output_folder(images,outputs)
    (outputs/'seg_mask').mkdir(parents=True,exist_ok=True)
    (outputs/'vis').mkdir(exist_ok=True)
    names=model.names if isinstance(model.names,dict) else dict(enumerate(model.names))
    if {normalize(v) for v in names.values()}!=set(CLASSES) or len(names)!=7:raise ValueError('Wrong model classes')
    records=[];times=[]
    files=sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png'])
    if not files or len({p.stem.casefold() for p in files})!=len(files):raise ValueError('No images or duplicate stems')
    for path in files:
        start=time.perf_counter();rgb=read_rgb(path);x0,y0,x1,y1=roi_box(rgb,roi);crop=rgb[y0:y1,x0:x1]
        result=model.predict(Image.fromarray(crop),device=device,imgsz=imgsz,conf=conf,max_det=500,retina_masks=True,augment=False,verbose=False)[0]
        if result.masks is None:mask=np.zeros(rgb.shape[:2],np.uint16);objects=[]
        else:
            masks=result.masks.data.cpu().numpy()>.5
            if masks.shape[1:]!=crop.shape[:2]:raise ValueError('Non-native prediction masks')
            mask,objects=output_instances(masks,result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy().astype(int),rgb.shape[:2],(x0,y0),names)
        Image.fromarray(mask).save(outputs/'seg_mask'/(path.stem+'.png'))
        overlay=rgb.copy()
        for o in objects:
            region=mask==o['id'];color=np.asarray([[255,50,50],[30,180,255],[80,220,70],[240,170,30],[180,70,220],[50,220,190],[230,120,160]][CLASSES.index(normalize(o['class']))])
            overlay[region]=(.55*rgb[region]+.45*color).astype(np.uint8)
            x,y=o['polygon'][0];cv2.putText(overlay,f"{o['id']}:{o['class']}",(x,max(y-10,20)),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),2)
        preview=Image.fromarray(overlay);preview.thumbnail((1200,1200));preview.save(outputs/'vis'/(path.stem+'.jpg'))
        records.append(dict(image_name=path.name,objects=objects));times.append(time.perf_counter()-start)
        print(path.name, len(objects),'beans')
    (outputs/'predictions.json').write_text(json.dumps(records,ensure_ascii=False))
    (outputs/'settings.json').write_text(json.dumps(dict(imgsz=imgsz,conf=conf,roi=roi,device=str(device),median_diagnostic_seconds=float(np.median(times)),timing_note='Colab diagnostic, not Raspberry Pi or official timing')))
    return outputs
