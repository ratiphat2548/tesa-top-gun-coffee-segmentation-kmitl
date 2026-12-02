"""CPU diagnostic timing; not the official competition timing harness."""
from pathlib import Path
import argparse,json,os,time
import numpy as np
from PIL import Image
from infer import local_weights,read_rgb,roi_box,output_instances,check_output_folder,CLASSES

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True)
    p.add_argument('--backend',choices=['auto','pt','ncnn'],default='auto')
    p.add_argument('--roi',choices=['auto','full'])
    p.add_argument('--warmup',type=int,default=3)
    args=p.parse_args()
    source=Path(args.input).resolve();out=Path(args.out).resolve()
    check_output_folder(source,out)
    images=sorted(f for f in source.iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png') and f.is_file())
    if not images:raise ValueError('No input images')
    if len({f.stem.casefold() for f in images})!=len(images):raise ValueError('Duplicate input stems')
    config_path=Path(args.weights)/'inference_config.json'
    config=json.loads(config_path.read_text()) if config_path.exists() else {}
    size=int(config.get('imgsz',640));conf=float(config.get('conf',.25));roi=args.roi or config.get('roi','auto')
    os.environ['YOLO_AUTOINSTALL']='false'
    from ultralytics import YOLO
    model=YOLO(str(local_weights(args.weights,args.backend)),task='segment')
    names=model.names if isinstance(model.names,dict) else dict(enumerate(model.names))
    if {str(v).lower() for v in names.values()}!=set(CLASSES):raise ValueError('Wrong model classes')
    options=dict(device='cpu',imgsz=size,conf=conf,rect=False,max_det=int(config.get('max_det',500)),retina_masks=True,augment=False,verbose=False)
    for _ in range(max(0,args.warmup)):model.predict(Image.fromarray(np.zeros((size,size,3),'uint8')),**options)
    (out/'seg_mask').mkdir(parents=True,exist_ok=True)
    times=[];records=[]
    for f in images:
        start=time.perf_counter();rgb=read_rgb(f);x0,y0,x1,y1=roi_box(rgb,roi)
        crop=rgb[y0:y1,x0:x1];pred=model.predict(Image.fromarray(crop),**options)[0]
        if pred.masks is None:mask=np.zeros(rgb.shape[:2],'uint16');objects=[]
        else:
            masks=pred.masks.data.cpu().numpy()>.5
            if masks.shape[1:]!=crop.shape[:2]:raise ValueError('Non-native masks')
            mask,objects=output_instances(masks,pred.boxes.conf.cpu().numpy(),pred.boxes.cls.cpu().numpy().astype(int),rgb.shape[:2],(x0,y0),names)
        Image.fromarray(mask).save(out/'seg_mask'/(f.stem+'.png'))
        elapsed=time.perf_counter()-start;times.append({'image':f.name,'seconds':elapsed,'beans':len(objects)})
        records.append({'image_name':f.name,'objects':objects})
        print(f.name,f'{elapsed:.4f}s',len(objects),'beans')
    (out/'predictions.json').write_text(json.dumps(records))
    report={'median_seconds':float(np.median([r['seconds'] for r in times])),
            'images':times,'warmup':args.warmup,'backend':args.backend,
            'note':'Read/ROI/predict/mask/PNG included; final JSON writing excluded; diagnostic only.'}
    (out/'benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
