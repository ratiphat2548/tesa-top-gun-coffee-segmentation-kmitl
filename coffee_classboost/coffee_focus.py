"""Day 3 source-isolated copy-paste and ordinary YOLO26s fine-tuning.

Inputs are explicit ground truth, never pseudo-labels. No KD or test adaptation.
All paths stored in state are relative to a stable local project root.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import gc, hashlib, itertools, json, shutil, stat, uuid, zipfile
import cv2
import numpy as np
from PIL import Image
import yaml
from .bean_augment import CLASSES, mask_polygon, _transform, _can_place, _shadow
from .infer import read_rgb, roi_box
from .evaluate_day3 import normalize, raster

PAIRS=[('broken','shell'),('good','immature'),('parchment','immature'),('black','husk')]
IMAGE_EXT={'.jpg','.jpeg','.png'}

def stamp():
    return datetime.now(ZoneInfo('Asia/Bangkok')).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def state(root):
    p=Path(root)/'focus_state.json'
    return json.loads(p.read_text()) if p.is_file() else {'version':1}

def update(root,**changes):
    s=state(root);s.update(changes);atomic(Path(root)/'focus_state.json',s);return s

def verified_copy(source,target):
    source,target=Path(source),Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if source.resolve()==target.resolve():raise ValueError('Source equals destination')
    tmp=target.with_name(target.name+'.partial');shutil.copy2(source,tmp)
    digest=sha(source)
    if sha(tmp)!=digest:raise IOError('Copy checksum mismatch: '+str(target))
    tmp.replace(target);return {'path':str(target),'sha256':digest,'bytes':target.stat().st_size}

def extract(archive,destination):
    dest=Path(destination).resolve()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Use an empty extraction folder: '+str(dest))
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist()
        if len(entries)>100000 or sum(i.file_size for i in entries)>25*1024**3:raise ValueError('ZIP too large')
        seen=set()
        for i in entries:
            p=(dest/i.filename).resolve()
            if not p.is_relative_to(dest) or stat.S_ISLNK(i.external_attr>>16) or p in seen:raise ValueError('Unsafe/duplicate ZIP entry')
            seen.add(p)
        z.extractall(dest)
    return dest

def ingest_new(root,archive):
    root=Path(root);s=state(root);digest=sha(archive)
    if s.get('new_zip_sha'):
        if s['new_zip_sha']!=digest:raise ValueError('Different new data: choose a new PROJECT_NAME')
        return s['new_summary']
    src=extract(archive,root/'inputs'/'new_raw')
    files=list(src.rglob('labels.json'))
    if len(files)!=1:raise ValueError('Expected exactly one supplied labels.json')
    records=json.loads(files[0].read_text(encoding='utf-8-sig'))
    if not isinstance(records,list) or not records:raise ValueError('labels.json must be a nonempty array')
    names=[r['image_name'] for r in records]
    if len(names)!=len(set(names)) or len({Path(n).stem.casefold() for n in names})!=len(names):raise ValueError('Duplicate image names/stems')
    image_dir=root/'inputs'/'new_images';image_dir.mkdir(parents=True)
    counts=Counter();inventory=[]
    for row in records:
        name=row['image_name']
        if Path(name).name!=name or Path(name).suffix.lower() not in IMAGE_EXT:raise ValueError('Invalid image_name')
        matches=[p for p in src.rglob(name) if p.is_file()]
        if len(matches)!=1:raise ValueError('Missing/ambiguous image: '+name)
        rgb=read_rgb(matches[0]);_,classes=raster(row['objects'],rgb.shape[:2]);counts.update(classes)
        verified_copy(matches[0],image_dir/name)
        inventory.append(dict(image_name=name,objects=len(classes),width=rgb.shape[1],height=rgb.shape[0],sha256=sha(matches[0]),class_counts=dict(Counter(classes))))
    atomic(root/'inputs'/'new_labels.json',records)
    summary={'images':len(records),'objects':sum(counts.values()),'class_counts':dict(counts),'inventory':inventory}
    update(root,new_zip_sha=digest,new_summary=summary)
    return summary

def find_datasets(base):
    base=Path(base);candidates=[]
    for p in [base,*[p.parent for p in base.rglob('data*.yaml')]]:
        if all((p/k/s).is_dir() for k in ['images','labels'] for s in ['train','val']):candidates.append(p.resolve())
    return sorted(set(candidates))

def class_order(dataset):
    for path in sorted(Path(dataset).glob('data*.yaml')):
        names=(yaml.safe_load(path.read_text()) or {}).get('names')
        if isinstance(names,dict):names=[names[k] for k in sorted(names,key=lambda k:int(k))]
        if names:
            names=[normalize(n) for n in names]
            if len(names)!=7 or set(names)!=set(CLASSES):raise ValueError('Old dataset classes do not match')
            return names
    raise FileNotFoundError('Old dataset must have data*.yaml with names')

def ingest_old(root,source):
    root=Path(root);source=Path(source)
    if state(root).get('old_ready'):return state(root)['old_summary']
    datasets=find_datasets(source)
    if len(datasets)!=1:raise ValueError('Expected one old dataset; set its exact folder. Candidates: '+str(datasets))
    src=datasets[0];order=class_order(src);dest=root/'inputs'/'old_dataset'
    if dest.exists():raise FileExistsError('Partial import exists; use a new PROJECT_NAME')
    summary={}
    for split in ['train','val']:
        paths=sorted(p for p in (src/'images'/split).iterdir() if p.suffix.lower() in IMAGE_EXT and p.is_file())
        if not paths or len({p.stem.casefold() for p in paths})!=len(paths):raise ValueError('Empty/duplicate old split')
        for kind in ['images','labels','masks']:(dest/kind/split).mkdir(parents=True,exist_ok=True)
        for p in paths:
            for kind,suffix in [('images',p.suffix),('labels','.txt')]:
                q=p if kind=='images' else src/kind/split/(p.stem+suffix)
                if not q.is_file():raise FileNotFoundError(q)
                shutil.copy2(q,dest/kind/split/q.name)
            mask=src/'masks'/split/(p.stem+'.png')
            if mask.is_file():shutil.copy2(mask,dest/'masks'/split/mask.name)
        summary[split]={'images':len(paths)}
    atomic(dest/'class_order.json',order)
    update(root,old_ready=True,old_summary=summary,old_source=str(src))
    return summary

def old_objects(dataset,image,verify_mask=True):
    dataset,image=Path(dataset),Path(image);split=image.parent.name
    order=json.loads((dataset/'class_order.json').read_text())
    with Image.open(image) as im:w,h=im.size
    objects=[]
    for line in (dataset/'labels'/split/(image.stem+'.txt')).read_text().splitlines():
        if not line.strip():continue
        vals=line.split();cid=int(vals[0]);xy=np.asarray(vals[1:],float)
        if not 0<=cid<7 or len(xy)<6 or len(xy)%2 or not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>1):raise ValueError('Invalid old label: '+image.name)
        xy=np.rint(xy.reshape(-1,2)*[w,h]).astype(int)
        objects.append(dict(id=len(objects)+1,**{'class':order[cid]},polygon=xy.tolist()))
    mask,_=raster(objects,(h,w))
    png=dataset/'masks'/split/(image.stem+'.png')
    if verify_mask and png.is_file():
        actual=np.asarray(Image.open(png))
        if actual.shape!=mask.shape or not np.array_equal(actual,mask):raise ValueError('Old polygon/mask mismatch: '+image.name)
    return objects,mask

def set_initial(root,weight):
    root,weight=Path(root),Path(weight);s=state(root);digest=sha(weight)
    if s.get('initial_sha'):
        if s['initial_sha']!=digest:raise ValueError('Initial model changed: use new project')
        return s['initial_sha']
    from ultralytics import YOLO
    model=YOLO(str(weight),task='segment')
    names=model.names
    order=[normalize(names[i]) for i in range(len(names))]
    if order!=CLASSES or model.task!='segment':raise ValueError('Initial weights need the same trained class order')
    head=type(model.model.model[-1]).__name__;scale=model.model.yaml.get('scale')
    params=sum(p.numel() for p in model.model.parameters())
    if head!='Segment26' or scale!='s':raise ValueError(f'Expected YOLO26s-seg; got {head}, scale={scale}')
    del model;gc.collect()
    verified_copy(weight,root/'initial'/'best.pt')
    update(root,initial_sha=digest,initial_source=str(weight),initial_parameters=params)
    return digest

def split_sources(root,val_count=4,seed=42,groups=None,val_names=None):
    root=Path(root);records=json.loads((root/'inputs/new_labels.json').read_text());names=sorted(r['image_name'] for r in records)
    groups=groups or {}
    if set(groups)-set(names):raise ValueError('Unknown filename in GROUPS_JSON')
    bygroup={}
    for name in names:bygroup.setdefault(str(groups.get(name,name)),[]).append(name)
    if len(bygroup)<2:raise ValueError('Need at least two independent groups')
    mapping={r['image_name']:Counter(normalize(o['class']) for o in r['objects']) for r in records}
    allcounts=sum(mapping.values(),Counter());keys=sorted(bygroup)
    rng=np.random.default_rng(seed);rng.shuffle(keys)
    if val_names:
        selected=set(val_names)
        if not selected<set(names):raise ValueError('Validation must be a nonempty proper subset')
        for members in bygroup.values():
            if selected.intersection(members) and not set(members)<=selected:raise ValueError('Group crosses train/val')
    else:
        if len(keys)>20:raise ValueError('Provide explicit val_names for >20 groups')
        best=None
        for count in range(1,len(keys)):
            for combo in itertools.combinations(keys,count):
                subset={name for key in combo for name in bygroup[key]}
                vc=sum((mapping[n] for n in subset),Counter());tc=allcounts-vc
                if any(vc[c]<1 or tc[c]<1 for c in CLASSES):continue
                score=(abs(len(subset)-val_count),sum(abs(vc[c]/allcounts[c]-val_count/len(names)) for c in CLASSES))
                if best is None or score<best[0]:best=(score,subset)
        if best is None:raise ValueError('No split covers seven classes on both sides; revise groups/val choice')
        selected=best[1]
    result={'train':sorted(set(names)-selected),'val':sorted(selected),'groups':{n:str(groups.get(n,n)) for n in names},'seed':seed,
            'physical_grouping_provided':bool(groups),'note':'Whole-image split. Without verified physical-bean grouping, repeated beans across photos can still leak.'}
    hashes={r['image_name']:sha(root/'inputs/new_images'/r['image_name']) for r in records}
    if {hashes[n] for n in result['train']} & {hashes[n] for n in result['val']}:raise ValueError('Exact duplicate image crosses splits')
    path=root/'split_manifest.json'
    if path.exists() and json.loads(path.read_text())!=result:raise ValueError('Split is already frozen: use a new PROJECT_NAME to change it')
    atomic(path,result);return result

def write_pair(root,split,stem,rgb,mask,class_names,meta):
    root=Path(root);h,w=mask.shape
    ids=np.unique(mask);ids=ids[ids!=0]
    if list(ids)!=list(range(1,len(class_names)+1)):raise ValueError('Invalid output instance IDs')
    lines=[]
    for oid,name in enumerate(class_names,1):
        contour=mask_polygon(mask==oid)
        coords=' '.join(f'{v:.9f}' for v in (contour/[w,h]).reshape(-1))
        lines.append(f'{CLASSES.index(normalize(name))} {coords}')
    for kind in ['images','labels','masks','metadata']:(root/kind/split).mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.asarray(rgb,np.uint8)).save(root/'images'/split/(stem+'.jpg'),quality=95,subsampling=0)
    Image.fromarray(mask.astype(np.uint16)).save(root/'masks'/split/(stem+'.png'))
    (root/'labels'/split/(stem+'.txt')).write_text('\n'.join(lines)+'\n')
    atomic(root/'metadata'/split/(stem+'.json'),meta)

def blank_paper(rgb,mask,rng):
    h,w=mask.shape;side=min(320,h//4,w//4);candidates=[]
    for _ in range(80):
        x=int(rng.integers(0,w-side+1));y=int(rng.integers(0,h-side+1))
        if mask[y:y+side,x:x+side].any():continue
        patch=rgb[y:y+side,x:x+side];hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
        if np.median(hsv[...,2])<120 or np.median(hsv[...,1])>40:continue
        score=float(hsv[...,1].mean()+hsv[...,2].std())
        candidates.append((score,patch.copy()))
    if not candidates:raise ValueError('No clear background patch; inspect source')
    return min(candidates,key=lambda v:v[0])[1]

def new_cutouts(root,split,rng):
    records={r['image_name']:r for r in json.loads((Path(root)/'inputs/new_labels.json').read_text())}
    pool=[];backgrounds=[]
    for name in split['train']:
        rgb=read_rgb(Path(root)/'inputs/new_images'/name);mask,classes=raster(records[name]['objects'],rgb.shape[:2])
        backgrounds.append({'source_id':name,'rgb':blank_paper(rgb,mask,rng)})
        for oid,cls in enumerate(classes,1):
            binary=mask==oid;mask_polygon(binary);ys,xs=np.where(binary)
            box=(max(0,xs.min()-2),max(0,ys.min()-2),min(mask.shape[1],xs.max()+3),min(mask.shape[0],ys.max()+3))
            x0,y0,x1,y1=box
            pool.append(dict(id=f'{name}:{oid}',source_id=name,class_name=cls,_class_id=CLASSES.index(cls),_rgb=rgb[y0:y1,x0:x1].copy(),_mask=binary[y0:y1,x0:x1].copy()))
    return pool,backgrounds

def focus_scene(pool,backgrounds,rng,size=640,hard_probability=.45):
    byclass={c:[r for r in pool if r['class_name']==c] for c in CLASSES}
    if any(not p for p in byclass.values()):raise ValueError('Training cutouts must cover all classes')
    focus=PAIRS[int(rng.integers(len(PAIRS)))] if rng.random()<hard_probability else None
    bg=backgrounds[int(rng.integers(len(backgrounds)))];canvas=cv2.resize(bg['rgb'],(size,size)).astype(np.float32)
    canvas*=float(rng.uniform(.97,1.03));labels=np.zeros((size,size),np.uint16);objects={}
    style=str(rng.choice(['sparse','contact','pile'],p=[.2,.3,.5]))
    lo,hi={'sparse':(6,14),'contact':(12,26),'pile':(22,44)}[style];count=int(rng.integers(lo,hi))
    center=rng.uniform(.35,.65,2)*size;spread={'sparse':.35,'contact':.22,'pile':.17}[style]*size
    direction=(int(rng.integers(2,7)*size/640),int(rng.integers(3,8)*size/640))
    for index in range(count):
        if focus and index<2:cls=focus[index]
        elif focus and rng.random()<.60:cls=focus[int(rng.integers(2))]
        else:cls=CLASSES[int(rng.integers(7))]
        candidates=byclass[cls];rec=candidates[int(rng.integers(len(candidates)))]
        try:color,alpha,hard=_transform(rec,rng,size,(45,125))
        except ValueError:continue
        h,w=hard.shape
        if max(h,w)>=size or hard.sum()<25:continue
        for _ in range(100):
            if style=='sparse':x=int(rng.integers(size-w+1));y=int(rng.integers(size-h+1))
            else:
                px,py=rng.normal(center,spread);x=int(np.clip(px-w/2,0,size-w));y=int(np.clip(py-h/2,0,size-h))
            if (labels[y:y+h,x:x+w][hard]!=0).mean()>{'sparse':0,'contact':.1,'pile':.35}[style]:continue
            if not _can_place(labels,hard,x,y,objects,.60,25):continue
            oid=len(objects)+1;_shadow(canvas,hard,x,y,rng,direction)
            patch=canvas[y:y+h,x:x+w];patch[:]=color*alpha[...,None]+patch*(1-alpha[...,None])
            labels[y:y+h,x:x+w][hard]=oid
            objects[oid]=dict(id=oid,**{'class':cls},source_id=rec['source_id'],source_cutout_id=rec['id'],original_area=int(hard.sum()),_bbox=[x,y,x+w,y+h])
            break
    if len(objects)<3:raise RuntimeError('Too few placed beans; retry the scene')
    if focus and not set(focus)<={o['class'] for o in objects.values()}:raise RuntimeError('Focus pair missing; retry')
    public=[{k:v for k,v in o.items() if not k.startswith('_')} for o in objects.values()]
    return np.clip(canvas,0,255).astype(np.uint8),labels,[o['class'] for o in objects.values()],dict(kind='new_synthetic',focus_pair=list(focus) if focus else None,style=style,background_source=bg['source_id'],objects=public)

def crop_real(rgb,mask):
    x0,y0,x1,y1=roi_box(rgb,'auto')
    outside=mask.copy();outside[y0:y1,x0:x1]=0
    if outside.any():
        # Never use labels to derive a tighter crop. Fall back to the entire image.
        x0,y0,x1,y1=0,0,rgb.shape[1],rgb.shape[0]
    return rgb[y0:y1,x0:x1].copy(),mask[y0:y1,x0:x1].copy(),[x0,y0,x1,y1]

def fingerprint(root):
    root=Path(root);h=hashlib.sha256()
    for prefix in ['dataset','initial','eval_sets','tools']:
        for p in sorted((root/prefix).rglob('*')):
            if p.is_file() and p.suffix.lower() in IMAGE_EXT|{'.txt','.json','.pt','.py'} and p.name not in ['validation_report.json']:
                h.update(str(p.relative_to(root)).encode());h.update(sha(p).encode())
    for name in ['split_manifest.json','build_settings.json']:
        h.update((root/name).read_bytes())
    return h.hexdigest()

def build(root,n_synthetic=800,real_augments=5,old_fraction=.35,hard_probability=.45,size=640,seed=42):
    root=Path(root);s=state(root)
    settings=dict(n_synthetic=int(n_synthetic),real_augments=int(real_augments),old_fraction=float(old_fraction),hard_probability=float(hard_probability),size=int(size),seed=int(seed))
    if s.get('prepared'):
        if json.loads((root/'build_settings.json').read_text())!=settings:raise ValueError('Build settings changed: use a new project')
        if fingerprint(root)!=s['fingerprint']:raise ValueError('Prepared data/initial weights changed')
        return s['build_summary']
    if not (s.get('initial_sha') and s.get('old_ready') and s.get('new_zip_sha')):raise ValueError('Import new data, old dataset and initial weights first')
    if n_synthetic<1 or real_augments<0 or not 0<old_fraction<.9 or not 0<=hard_probability<=1 or size<128 or size%32:raise ValueError('Invalid build settings')
    dest=root/'dataset'
    if dest.exists():raise FileExistsError('Partial dataset exists: choose a new project or restore a complete prepared backup')
    split=json.loads((root/'split_manifest.json').read_text());atomic(root/'build_settings.json',settings)
    rng=np.random.default_rng(seed);pool,bgs=new_cutouts(root,split,rng)
    originals={r['image_name']:r for r in json.loads((root/'inputs/new_labels.json').read_text())}
    for phase in ['train','val']:
        for name in split[phase]:
            rgb=read_rgb(root/'inputs/new_images'/name);mask,classes=raster(originals[name]['objects'],rgb.shape[:2]);crop,cm,box=crop_real(rgb,mask)
            for index in range(1+(real_augments if phase=='train' else 0)):
                cr,cma=crop.copy(),cm.copy()
                if index:
                    k=int(rng.integers(4));cr=np.rot90(cr,k).copy();cma=np.rot90(cma,k).copy()
                    if rng.random()<.5:cr=cr[:,::-1].copy();cma=cma[:,::-1].copy()
                    cr=np.clip(cr.astype(float)*rng.uniform(.96,1.04)+rng.uniform(-2,2),0,255).astype(np.uint8)
                stem=f'new_real_{Path(name).stem}_a{index:02}'
                write_pair(dest,phase,stem,cr,cma,classes,dict(kind='new_real',source_id=name,source_split=phase,roi=box,variant=index))
    try:from tqdm.auto import tqdm
    except ImportError:
        def tqdm(iterable,**kwargs):return iterable
    for i in tqdm(range(n_synthetic),desc='Copy-paste train only'):
        for attempt in range(20):
            try:rgb,mask,classes,meta=focus_scene(pool,bgs,rng,size,hard_probability);break
            except RuntimeError:
                if attempt==19:raise
        write_pair(dest,'train',f'new_synth_{i:05}',rgb,mask,classes,meta)
    old=root/'inputs/old_dataset'
    oldtrain=sorted(p for p in (old/'images/train').iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT)
    # Exact source-image duplication cannot cross into either validation set.
    oldval=sorted(p for p in (old/'images/val').iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT)
    valhashes={sha(p) for p in oldval}|{sha(root/'inputs/new_images'/n) for n in split['val']}
    if any(sha(root/'inputs/new_images'/n) in valhashes for n in split['train']):raise ValueError('New train image duplicates held-out data')
    if any(sha(p) in valhashes for p in oldtrain):raise ValueError('Old train image duplicates held-out data')
    new_count=len(split['train'])*(1+real_augments)+n_synthetic
    number=min(len(oldtrain),int(round(new_count*old_fraction/(1-old_fraction))))
    rng.shuffle(oldtrain);chosen=oldtrain[:number]
    # Ensure the old rehearsal sample covers all seven classes without touching val.
    remaining=set(CLASSES)
    for p in chosen:
        objs,_=old_objects(old,p);remaining-={normalize(o['class']) for o in objs}
    for p in oldtrain[number:]:
        if not remaining:break
        objs,_=old_objects(old,p)
        if remaining & {normalize(o['class']) for o in objs}:chosen.append(p);remaining-={normalize(o['class']) for o in objs}
    if remaining:raise ValueError('Old train does not cover classes: '+str(remaining))
    for i,p in enumerate(tqdm(chosen,desc='Old train rehearsal')):
        objs,mask=old_objects(old,p)
        write_pair(dest,'train',f'old_{i:05}_{p.stem}',read_rgb(p),mask,[o['class'] for o in objs],dict(kind='old_train',source_id=p.name,source_split='train'))
    # Evaluation always uses untouched native full new images, not augmented/cropped ones.
    for phase in ['new_val','old_val']:
        folder=root/'eval_sets'/phase/'images';folder.mkdir(parents=True)
        records=[]
        if phase=='new_val':
            for name in split['val']:shutil.copy2(root/'inputs/new_images'/name,folder/name);records.append(originals[name])
        else:
            for p in oldval:shutil.copy2(p,folder/p.name);objs,_=old_objects(old,p);records.append(dict(image_name=p.name,objects=objs))
        atomic(folder.parent/'labels.json',records)
    summary=dict(new_real_train=len(split['train'])*(1+real_augments),new_synthetic=n_synthetic,old_train=len(chosen),train_images=new_count+len(chosen),new_val_images=len(split['val']),old_val_images=len(oldval),actual_old_fraction=len(chosen)/(new_count+len(chosen)),note='Framework validation uses only new real validation images, cropped by image-only ROI; old validation is evaluated separately. Physical-bean independence is not guaranteed without group metadata.')
    atomic(root/'dataset_manifest.json',summary)
    data_yaml(root);audit(root)
    update(root,prepared=True,build_summary=summary,fingerprint=fingerprint(root))
    return summary

def data_yaml(root):
    root=Path(root).resolve();p=root/'data_runtime.yaml'
    p.write_text(yaml.safe_dump(dict(path=str(root/'dataset'),train='images/train',val='images/val',names=dict(enumerate(CLASSES))),sort_keys=False))
    return p

def audit(root):
    from .bean_augment import validate_dataset
    root=Path(root);report=validate_dataset(root/'dataset')
    split=json.loads((root/'split_manifest.json').read_text());valid=set(split['val']);train=set(split['train'])
    sources=set();focus=Counter();counts=Counter()
    for p in (root/'dataset/metadata/train').glob('*.json'):
        row=json.loads(p.read_text());counts[row['kind']]+=1
        if row['kind']=='new_synthetic':
            sources.add(row['background_source']);sources.update(o['source_id'] for o in row['objects'])
            if row['focus_pair']:focus[' / '.join(row['focus_pair'])]+=1
        elif row['kind']=='new_real':sources.add(row['source_id'])
    if sources & valid or not sources<=train:raise ValueError('Validation source leaked into train')
    report.update(train_sources=sorted(sources),focus_pair_images=dict(focus),train_kinds=dict(counts))
    atomic(root/'audit.json',report);return report

def evaluate_weights(root,phase,scope='new_val',backend='pt'):
    from ultralytics import YOLO
    from .evaluate_day3 import predict,evaluate
    import torch
    root=Path(root);s=state(root)
    if fingerprint(root)!=s['fingerprint']:raise ValueError('Dataset changed')
    if phase=='before':weight=root/'initial/best.pt'
    elif phase=='after':weight=root/s['training']['best']
    else:raise ValueError('Unknown phase')
    path=weight
    if backend=='ncnn':
        info=s.get('ncnn')
        if not info or info['pt_sha']!=sha(weight):raise ValueError('Export this selected checkpoint first')
        path=root/info['path']
    out=root/'reports'/f'{phase}_{scope}_{backend}_{stamp()}'
    model=YOLO(str(path),task='segment')
    try:
        predict(model,root/'eval_sets'/scope/'images',out,imgsz=640,conf=.25,roi='auto',device=0 if backend=='pt' and torch.cuda.is_available() else 'cpu')
        report=evaluate(root/'eval_sets'/scope/'images',root/'eval_sets'/scope/'labels.json',out)
    finally:
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    report.update(weights_sha=sha(weight),fingerprint=s['fingerprint'],phase=phase,scope=scope,backend=backend,output_dir=str(out.relative_to(root)))
    atomic(root/'reports'/f'{phase}_{scope}_{backend}.json',report)
    return report

def comparison(root):
    root=Path(root);s=state(root);rows=[]
    for phase,scope,backend in itertools.product(['before','after'],['new_val','old_val'],['pt','ncnn']):
        p=root/'reports'/f'{phase}_{scope}_{backend}.json'
        if not p.exists():continue
        r=json.loads(p.read_text());weight=root/'initial/best.pt' if phase=='before' else root/s['training']['best']
        if r['fingerprint']!=s['fingerprint'] or r['weights_sha']!=sha(weight):raise ValueError('Stale report: '+str(p))
        m=r['summary'];rows.append(dict(phase=phase,scope=scope,backend=backend,images=m['images'],mean_IoU=m['mean_iou_per_max_count'],F1_95_class=m['F1_IoU0.95_class_aware']['micro_f1'],F1_95_geometry=m['F1_IoU0.95_class_agnostic']['micro_f1'],F1_50_class=m['F1_IoU0.50_class_aware']['micro_f1'],predicted=m['n_pred'],ground_truth=m['n_gt']))
    return rows

def checkpoint_sync(root,drive_dir):
    root,drive_dir=Path(root),Path(drive_dir);s=state(root);copied=[]
    previous=drive_dir/'progress/focus_state.json'
    if previous.is_file() and json.loads(previous.read_text()).get('fingerprint')!=s.get('fingerprint'):
        raise ValueError('Drive progress belongs to different prepared data: use a new project name')
    for name in ['best','last']:
        rel=s.get('training',{}).get(name)
        if rel and (root/rel).is_file():
            dst=drive_dir/'progress'/rel
            if not dst.is_file() or sha(dst)!=sha(root/rel):copied.append(verified_copy(root/rel,dst))
    # State is written last so it never claims a checkpoint copy not yet completed.
    atomic(drive_dir/'progress'/'focus_state.json',s)
    atomic(drive_dir/'progress'/'last_sync.json',{'time':stamp(),'files':copied})
    print('Drive checkpoint sync complete:',drive_dir/'progress')

def save_bundle(root,drive_dir,name='full_session'):
    root,drive_dir=Path(root),Path(drive_dir)
    if drive_dir.resolve().is_relative_to(root.resolve()):raise ValueError('Backup must be outside local workspace')
    if not state(root).get('prepared'):raise ValueError('Build and audit data first')
    archive=root.parent/(root.name+'_'+name+'_'+stamp()+'.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix not in ['.partial','.cache'] and '__pycache__' not in p.parts:z.write(p,p.relative_to(root))
    result=verified_copy(archive,drive_dir/archive.name);archive.unlink()
    result['fingerprint']=state(root)['fingerprint']
    atomic(drive_dir/(name+'_latest.json'),result)
    return result

def restore_bundle(archive,root,drive_dir=None):
    root=Path(root);extract(archive,root)
    if drive_dir and (Path(drive_dir)/'progress/focus_state.json').is_file():
        # Progress from the same project may be newer than the prepared bundle.
        latest=json.loads((Path(drive_dir)/'progress/focus_state.json').read_text())
        restored=state(root)
        if latest.get('fingerprint')!=restored.get('fingerprint'):raise ValueError('Progress belongs to another dataset')
        a=latest.get('training',{});b=restored.get('training',{})
        if a.get('last_completed_epoch',0)>b.get('last_completed_epoch',0):
            for name in ['best','last']:
                rel=a.get(name)
                if rel:verified_copy(Path(drive_dir)/'progress'/rel,root/rel)
            atomic(root/'focus_state.json',latest)
    data_yaml(root)
    if fingerprint(root)!=state(root)['fingerprint']:raise ValueError('Restored data fingerprint mismatch')
    return state(root)

def train(root,drive_dir,epochs=30,batch=2,patience=8,lr0=.0001,resume=False,backup_every=1):
    import torch
    from ultralytics import YOLO
    root,drive_dir=Path(root),Path(drive_dir);s=state(root)
    if not torch.cuda.is_available():raise RuntimeError('Select an NVIDIA GPU runtime before training')
    if fingerprint(root)!=s.get('fingerprint'):raise ValueError('Dataset changed; use a new project')
    baseline=root/'reports/before_new_val_pt.json'
    if not baseline.is_file():raise ValueError('Evaluate baseline on new val first')
    report=json.loads(baseline.read_text())
    if report.get('fingerprint')!=s['fingerprint'] or report.get('weights_sha')!=s['initial_sha']:
        raise ValueError('Baseline evaluation is stale; evaluate it again')
    if epochs<1 or batch<1 or patience<1 or lr0<=0 or backup_every<1:raise ValueError('Invalid training settings')
    if not (drive_dir/'prepared_latest.json').is_file():raise ValueError('Run the prepared Drive backup cell before training')
    if json.loads((drive_dir/'prepared_latest.json').read_text()).get('fingerprint')!=s['fingerprint']:
        raise ValueError('Prepared backup is from different data: use a new project name')
    if resume:
        if not s.get('training',{}).get('last'):raise ValueError('No checkpoint to resume')
        checkpoint=root/s['training']['last'];meta=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if meta.get('epoch',-1)<0 or meta.get('optimizer') is None:raise ValueError('Completed/stripped checkpoint cannot resume; start a different project from best.pt')
        args=meta.get('train_args',{})
        if int(meta['epoch'])+1>=int(args.get('epochs',0)):raise ValueError('Original epoch target reached')
        del meta;gc.collect();model=YOLO(str(checkpoint));kwargs=dict(resume=True,data=str(data_yaml(root)))
    else:
        prior=s.get('training',{})
        if prior:
            if not prior.get('last') and prior.get('status')=='interrupted':
                print('No completed-epoch checkpoint; restarting from initial weights with the current settings.')
            else:raise ValueError('Training run already exists: use RESUME for interruption or a new PROJECT_NAME for another experiment')
        model=YOLO(str(root/'initial/best.pt'))
        kwargs=dict(data=str(data_yaml(root)),epochs=int(epochs),batch=int(batch),patience=int(patience),imgsz=640,device=0,workers=2,
            optimizer='AdamW',lr0=float(lr0),lrf=.1,warmup_epochs=1,seed=42,deterministic=True,amp=True,
            mask_ratio=1,overlap_mask=True,mosaic=0.,close_mosaic=0,mixup=0.,copy_paste=0.,degrees=0.,
            translate=.03,scale=.08,hsv_h=0.,hsv_s=.03,hsv_v=.08,fliplr=.5,flipud=.5,
            distill_model=None,dis=0.,save=True,save_period=-1,plots=True,
            project=str(root/'runs'),name='finetune',exist_ok=False)
        update(root,training={'status':'starting','settings':kwargs,'fingerprint':s['fingerprint']})
    def persist(trainer,completed=False,status=None):
        current=state(root);rec=current['training'];folder=Path(trainer.save_dir).resolve()
        if not folder.is_relative_to(root.resolve()):raise ValueError('Run escaped project root')
        rec['run_dir']=str(folder.relative_to(root.resolve()));rec['last_seen_epoch']=int(getattr(trainer,'epoch',-1))+1
        if completed:rec['last_completed_epoch']=int(trainer.epoch)+1
        if status:rec['status']=status
        for key in ['best','last']:
            p=folder/'weights'/(key+'.pt')
            if p.is_file():rec[key]=str(p.relative_to(root.resolve()))
        atomic(root/'focus_state.json',current)
    def on_save(trainer):
        persist(trainer,True,'training')
        if (trainer.epoch+1)%backup_every==0:checkpoint_sync(root,drive_dir)
    model.add_callback('on_model_save',on_save)
    status='interrupted'
    try:
        result=model.train(**kwargs);status='completed';return result
    finally:
        trainer=getattr(model,'trainer',None)
        if trainer is not None and getattr(trainer,'save_dir',None) is not None:
            persist(trainer,status=status)
            try:checkpoint_sync(root,drive_dir)
            except Exception as error:print('DRIVE BACKUP FAILED — local checkpoint remains:',error)
        else:
            current=state(root);current['training']['status']=status;atomic(root/'focus_state.json',current)
        del model;gc.collect();torch.cuda.empty_cache()

def export_pi(root,drive_dir,phase='after',export_size=640):
    from ultralytics import YOLO
    import torch
    root=Path(root);s=state(root)
    weight=root/'initial/best.pt' if phase=='before' else root/s['training']['best']
    folder=root/'exports'/('focus_s_'+phase+'_'+stamp());folder.mkdir(parents=True)
    shutil.copy2(weight,folder/'best.pt');model=YOLO(str(folder/'best.pt'),task='segment')
    try:ncnn=Path(model.export(format='ncnn',imgsz=export_size,device='cpu'))
    finally:
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    update(root,ncnn={'path':str(ncnn.relative_to(root)),'pt_sha':sha(weight),'phase':phase,'imgsz':export_size})
    kit=root/'exports'/('coffee_day3_s_pi_'+phase+'_'+stamp());kit.mkdir()
    tools=root/'tools'
    for name in ['infer.py','benchmark_pi.py','requirements_pi.txt','README_PI.md']:
        shutil.copy2(tools/name,kit/{'requirements_pi.txt':'requirements.txt','README_PI.md':'README.md'}.get(name,name))
    dest=kit/'weights';dest.mkdir();shutil.copy2(weight,dest/'best.pt');shutil.copytree(ncnn,dest/'best_ncnn_model')
    atomic(dest/'inference_config.json',{'imgsz':export_size,'conf':.25,'roi':'auto','max_det':500})
    samples=kit/'sample_input';samples.mkdir()
    for p in sorted((root/'eval_sets/new_val/images').iterdir())[:3]:shutil.copy2(p,samples/p.name)
    atomic(kit/'provenance.json',{'phase':phase,'pt_sha256':sha(weight),'dataset_fingerprint':s['fingerprint'],'note':'Pi inference/benchmark kit, not full HTTP/MQTT submission'})
    atomic(kit/'checksums.json',{str(p.relative_to(kit)):sha(p) for p in kit.rglob('*') if p.is_file()})
    archive=Path(shutil.make_archive(str(kit),'zip',kit.parent,kit.name))
    result=verified_copy(archive,Path(drive_dir)/archive.name)
    print('Pi ZIP saved + verified:',result['path']);return result
