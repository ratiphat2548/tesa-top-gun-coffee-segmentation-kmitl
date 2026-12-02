"""Source-isolated coffee class recovery, validation and NCNN FP16 handoff.

All annotations remain user supplied. No pseudo labels, test-time augmentation,
pruning, or validation objects are used to create training examples.
"""
from pathlib import Path, PurePosixPath
from collections import Counter
from copy import deepcopy
import gc, hashlib, json, os, shutil, stat, time, zipfile
import numpy as np
import cv2
from PIL import Image
import yaml
from . import coffee_focus as f
from . import evaluate_day3 as ev
from .infer import read_rgb, roi_box

CLASSES = ev.CLASSES
IMAGE_EXT = {'.jpg', '.jpeg', '.png'}
DEFAULT_PAIRS = [('broken','shell'),('good','immature'),('parchment','immature'),('black','husk')]

def load(root):
    p=Path(root)/'state.json'
    return json.loads(p.read_text()) if p.is_file() else {'version':1,'trials':{},'artifacts':{}}

def save(root,drive,state):
    state['updated_unix']=time.time()
    f.atomic(Path(root)/'state.json',state)
    f.verified_copy(Path(root)/'state.json',Path(drive)/'state.json')

def files(path):
    p=Path(path)
    return [p] if p.is_file() else sorted(q for q in p.rglob('*') if q.is_file() and '__pycache__' not in q.parts and q.suffix!='.pyc')

def digest(path):
    p=Path(path)
    if p.is_file():return f.sha(p)
    return hashlib.sha256(json.dumps([(str(q.relative_to(p)),f.sha(q)) for q in files(p)]).encode()).hexdigest()

def sync_file(root,drive,path):
    p=Path(path);return f.verified_copy(p,Path(drive)/p.relative_to(root))

def sync_artifact(root,drive,path):
    for p in files(path):sync_file(root,drive,p)

def clean_staging(path):
    p=Path(path)
    if not p.name.endswith('_building'):raise ValueError('Unexpected staging directory')
    if p.exists():shutil.rmtree(p)
    p.mkdir(parents=True)

def safe_members(z):
    seen=set()
    for i in z.infolist():
        p=PurePosixPath(i.filename)
        if p.is_absolute() or '..' in p.parts or '\\' in i.filename or stat.S_ISLNK(i.external_attr>>16):
            raise ValueError('Unsafe archive entry: '+i.filename)
        if i.filename in seen:raise ValueError('Duplicate archive entry')
        seen.add(i.filename)
    return z.infolist()

def copy_archive(source,destination,expected_sha=None):
    from tqdm.auto import tqdm
    source,destination=Path(source),Path(destination)
    if not source.is_file():raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(destination.parent).free < source.stat().st_size+512*1024**2:
        raise OSError('Not enough Colab disk space to copy ZIP')
    tmp=destination.with_suffix('.partial')
    with source.open('rb') as a,tmp.open('wb') as b,tqdm(total=source.stat().st_size,unit='B',unit_scale=True,desc='Drive → Colab') as progress:
        while True:
            block=a.read(16*1024**2)
            if not block:break
            b.write(block);progress.update(len(block))
    if tmp.stat().st_size!=source.stat().st_size:raise IOError('Incomplete ZIP copy')
    if expected_sha and f.sha(tmp)!=expected_sha:raise ValueError('Backup checksum mismatch')
    tmp.replace(destination);return destination

def init(root,drive,settings):
    root,drive=Path(root),Path(drive)
    root.mkdir(parents=True,exist_ok=True);drive.mkdir(parents=True,exist_ok=True)
    config=root/'config.json'
    if config.is_file() and json.loads(config.read_text())!=settings:
        raise ValueError('Settings changed. Use a new PROJECT_NAME; keep the previous run.')
    f.atomic(config,settings);sync_file(root,drive,config)
    s=load(root)
    if s.get('project_name') and s['project_name']!=root.name:raise ValueError('Project name mismatch')
    s['project_name']=root.name;save(root,drive,s);return s

def import_source(root,drive,mode,runtime_path,archive_path='',source_drive='',baseline_override=''):
    root,drive=Path(root),Path(drive);s=load(root)
    if s.get('source_ready'):
        if not (root/'models/baseline.pt').is_file():raise FileNotFoundError('Restore this project backup first')
        if f.sha(root/'models/baseline.pt')!=s['baseline_sha']:raise ValueError('Baseline changed')
        return s['source_summary']
    if baseline_override:raise ValueError('Use the original fine-tuned checkpoint recorded in focus_state.json')
    staging=root/'source_building';clean_staging(staging)
    local_zip=None
    if mode=='existing_runtime':
        src=Path(runtime_path).resolve()
        if not (src/'focus_state.json').is_file():raise FileNotFoundError('Original fine-tune workspace not found; choose drive_zip')
        original=f.state(src)
        best=original.get('training',{}).get('best')
        if not best:raise ValueError('Source is missing the fine-tuned best checkpoint')
        for prefix in ['dataset','initial','eval_sets','tools','inputs/new_images']:
            if not (src/prefix).is_dir():raise FileNotFoundError(src/prefix)
            shutil.copytree(src/prefix,staging/prefix,ignore=shutil.ignore_patterns('__pycache__','*.cache','*.pyc'))
        for name in ['focus_state.json','split_manifest.json','build_settings.json','dataset_manifest.json','inputs/new_labels.json',best]:
            if (src/name).is_file():
                (staging/name).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/name,staging/name)
    elif mode=='drive_zip':
        expected=None
        if archive_path.strip():archive=Path(archive_path)
        else:
            base=Path(source_drive)
            pointer=next((base/n for n in ['after_pruning_latest.json','full_session_latest.json'] if (base/n).is_file()),None)
            if pointer is None:
                options='\n'.join(str(p) for p in sorted(base.glob('*.zip')))
                raise FileNotFoundError('Set SOURCE_ZIP to a full fine-tune session ZIP. Available ZIPs:\n'+options)
            info=json.loads(pointer.read_text());archive=Path(info['path']);expected=info.get('sha256')
        local_zip=copy_archive(archive,root.parent/(root.name+'_source.zip'),expected)
        with zipfile.ZipFile(local_zip) as z:
            members=safe_members(z)
            states=[i for i in members if PurePosixPath(i.filename).name=='focus_state.json']
            if len(states)!=1:raise ValueError('Use a full Day3_Finetune session ZIP, not a Pi/weights-only ZIP')
            base=PurePosixPath(states[0].filename).parent
            original=json.loads(z.read(states[0]));best=original.get('training',{}).get('best')
            if not best:raise ValueError('ZIP does not contain the fine-tuned checkpoint record')
            best_path=PurePosixPath(best)
            if best_path.is_absolute() or '..' in best_path.parts:raise ValueError('Unsafe source checkpoint path')
            allowed=['dataset/','initial/','eval_sets/','tools/','inputs/new_images/']
            named={'focus_state.json','split_manifest.json','build_settings.json','dataset_manifest.json','inputs/new_labels.json',best}
            selected=[]
            for item in members:
                try:relative=PurePosixPath(item.filename).relative_to(base).as_posix()
                except ValueError:continue
                if item.is_dir() or '__pycache__' in relative or relative.endswith(('.cache','.pyc')):continue
                if relative in named or any(relative.startswith(prefix) for prefix in allowed):selected.append((item,relative))
            needed=sum(i.file_size for i,_ in selected)
            if needed>shutil.disk_usage(staging).free-512*1024**2:raise OSError('Insufficient disk for source data')
            for item,relative in selected:
                out=staging/relative;out.parent.mkdir(parents=True,exist_ok=True)
                with z.open(item) as a,out.open('wb') as b:shutil.copyfileobj(a,b,16*1024**2)
    else:raise ValueError('Unknown SOURCE_MODE')
    best=original['training']['best']
    if not (staging/best).is_file():raise FileNotFoundError('Fine-tuned best.pt missing from source')
    if f.fingerprint(staging)!=original.get('fingerprint'):raise ValueError('Source fingerprint mismatch; source data/tools were modified')
    split=json.loads((staging/'split_manifest.json').read_text())
    if set(split['train'])&set(split['val']):raise ValueError('Source train/val overlap')
    groups=split.get('groups',{})
    if {groups.get(n,n) for n in split['train']} & {groups.get(n,n) for n in split['val']}:
        raise ValueError('Source group crosses train/val')
    from ultralytics import YOLO
    probe=YOLO(str(staging/best),task='segment')
    if [str(probe.names[i]).lower() for i in range(7)]!=CLASSES:raise ValueError('Wrong baseline class order')
    if type(probe.model.model[-1]).__name__!='Segment26':raise ValueError('Expected original YOLO26s segmentation checkpoint')
    del probe;gc.collect()
    staging.replace(root/'source')
    f.verified_copy(root/'source'/best,root/'models/baseline.pt');sync_file(root,drive,root/'models/baseline.pt')
    s.update(source_ready=True,baseline_sha=f.sha(root/'models/baseline.pt'),source_fingerprint=original['fingerprint'],
        eval_hashes={scope:dataset_files_digest(root/'source/eval_sets'/scope) for scope in ['new_val','old_val']},source_summary={
        'fine_tuned_checkpoint':best,'train_sources':len(split['train']),'new_val_sources':len(split['val']),
        'physical_grouping_provided':split.get('physical_grouping_provided',False),
        'note':'Original split is retained. Independence of physical beans is not guaranteed without verified group metadata.'})
    save(root,drive,s)
    if local_zip:local_zip.unlink()
    return s['source_summary']

class EvalModel:
    def __init__(self,path,device='cpu'):
        from ultralytics import YOLO
        self.inner=YOLO(str(path),task='segment');self.inner.overrides['device']=device;self.names=self.inner.names;self.device=device
    def predict(self,*args,**kwargs):
        kwargs.update(rect=False,device=self.device)
        return self.inner.predict(*args,**kwargs)

def evaluate(root,drive,tag,weight,scope,device='cpu'):
    root,drive,weight=Path(root),Path(drive),Path(weight);s=load(root)
    data=root/'eval_sets'/scope if (root/'eval_sets'/scope).is_dir() else root/'source/eval_sets'/scope
    if scope=='train_mining':data=root/'train_mining'
    conf=json.loads((root/'config.json').read_text())['conf']
    data_sha=dataset_files_digest(data)
    if scope in s.get('eval_hashes',{}) and data_sha!=s['eval_hashes'][scope]:raise ValueError('Held-out validation changed')
    signature={'model_sha':digest(weight),'data_sha':data_sha, 'conf':conf,'imgsz':640,'roi':'auto','rect':False,'device':str(device)}
    out=root/'reports'/tag/scope;record=out/'evaluation.json'
    if record.is_file():
        report=json.loads(record.read_text())
        if report.get('signature')!=signature:raise ValueError('Stale evaluation: '+str(record))
        return report
    if out.exists() and any(out.iterdir()):
        # Preserve interrupted output rather than mix old masks with a new run.
        out.rename(out.with_name(out.name+'_interrupted_'+f.stamp()))
    model=EvalModel(weight,device)
    try:
        ev.predict(model,data/'images',out,imgsz=640,conf=conf,roi='auto',device=device)
        report=ev.evaluate(data/'images',data/'labels.json',out)
    finally:del model;gc.collect()
    report['signature']=signature;report['note']='Validation or train-mining diagnostic, not hidden test. Native PNG/polygon consistency verified; Colab timing is not Pi latency.'
    f.atomic(record,report);sync_file(root,drive,record)
    return report

def dataset_files_digest(folder):
    folder=Path(folder);h=hashlib.sha256()
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.suffix.lower() in IMAGE_EXT|{'.txt','.json'}:
            h.update(str(p.relative_to(folder)).encode());h.update(f.sha(p).encode())
    return h.hexdigest()

def mine_train(root,drive):
    root=Path(root);source=root/'source';split=json.loads((source/'split_manifest.json').read_text())
    folder=root/'train_mining'
    if not (folder/'labels.json').is_file():
        (folder/'images').mkdir(parents=True,exist_ok=True)
        records={r['image_name']:r for r in json.loads((source/'inputs/new_labels.json').read_text())}
        chosen=[]
        for name in split['train']:
            shutil.copy2(source/'inputs/new_images'/name,folder/'images'/name);chosen.append(records[name])
        if (root/'extra/inputs/new_labels.json').is_file():
            for row in json.loads((root/'extra/inputs/new_labels.json').read_text()):
                shutil.copy2(root/'extra/inputs/new_images'/row['image_name'],folder/'images'/row['image_name']);chosen.append(row)
        f.atomic(folder/'labels.json',chosen)
    report=evaluate(root,drive,'baseline',root/'models/baseline.pt','train_mining')
    errors=[]
    for row in report['images']:
        aware=row['F1_IoU0.50_class_aware'];agnostic=row['F1_IoU0.50_class_agnostic']
        cost=(aware['fp']+aware['fn'])-(agnostic['fp']+agnostic['fn'])
        errors.append({'image_name':row['image_name'],'class_error_cost':cost,'fp':aware['fp'],'fn':aware['fn']})
    hard=[r['image_name'] for r in sorted(errors,key=lambda r:(-r['class_error_cost'],r['image_name'])) if r['class_error_cost']>0][:4]
    pairs=[]
    for row in report['class_confusions']:
        if row['true']==row['predicted']:continue
        pair=tuple(sorted([row['true'],row['predicted']]))
        if pair not in pairs:pairs.append(pair)
    for pair in DEFAULT_PAIRS:
        pair=tuple(sorted(pair))
        if pair not in pairs:pairs.append(pair)
    # Preserve the four known problem pairs; add at most two further train-only confusions.
    known=[tuple(sorted(pair)) for pair in DEFAULT_PAIRS]
    pairs=known+[p for p in pairs if p not in known][:2]
    selection={'hard_train_sources':hard,'pairs':[list(p) for p in pairs],'train_errors':errors,
        'note':'Mined from train sources only. Class labels are never replaced by predictions.'}
    f.atomic(root/'train_focus.json',selection);sync_file(root,drive,root/'train_focus.json');return selection

def import_extra(root,drive,archive_path=''):
    root,drive=Path(root),Path(drive);s=load(root)
    if not archive_path.strip():return s.get('extra_summary',{'images':0,'note':'No extra labeled real images supplied.'})
    archive=Path(archive_path)
    if not archive.is_file():raise FileNotFoundError(archive)
    sha=f.sha(archive)
    if s.get('extra_sha'):
        if sha!=s['extra_sha']:raise ValueError('Extra data changed; use a new project')
        return s['extra_summary']
    if s.get('prepared') or (root/'train_mining/labels.json').is_file():raise ValueError('Import extra data before mining/building; use a new project to change frozen data')
    staging=root/'extra_building';clean_staging(staging)
    with zipfile.ZipFile(archive) as z:
        members=safe_members(z)
        if sum(i.file_size for i in members)>min(8*1024**3,shutil.disk_usage(staging).free-512*1024**2):raise OSError('Extra ZIP too large')
        z.extractall(staging/'raw')
    labels=list((staging/'raw').rglob('labels.json'))
    if len(labels)!=1:raise ValueError('Extra ZIP needs exactly one labels.json array, using image_name and objects/id/class/polygon')
    rows=json.loads(labels[0].read_text(encoding='utf-8-sig'))
    if not isinstance(rows,list) or not rows:raise ValueError('Extra labels must be a nonempty array')
    existing={f.sha(p) for scope in ['new_val','old_val'] for p in (root/'source/eval_sets'/scope/'images').iterdir() if p.is_file()}
    existing|={f.sha(p) for p in (root/'source/inputs/new_images').iterdir() if p.is_file()}
    converted=[];counts=Counter();seen=set()
    for i,row in enumerate(rows):
        name=row['image_name']
        if Path(name).name!=name or Path(name).suffix.lower() not in IMAGE_EXT or name.casefold() in seen:raise ValueError('Invalid/duplicate extra filename')
        seen.add(name.casefold());matches=list((staging/'raw').rglob(name))
        if len(matches)!=1:raise ValueError('Missing/ambiguous extra image: '+name)
        image=matches[0];image_sha=f.sha(image)
        if image_sha in existing:raise ValueError('Extra image duplicates existing or held-out source: '+name)
        existing.add(image_sha);rgb=read_rgb(image);_,names=ev.raster(row['objects'],rgb.shape[:2]);counts.update(names)
        new_name=f'extra_{i:05}_'+name
        dest=staging/'inputs/new_images'/new_name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(image,dest)
        converted.append({**row,'image_name':new_name})
    f.atomic(staging/'inputs/new_labels.json',converted);shutil.rmtree(staging/'raw');staging.replace(root/'extra')
    s['extra_sha']=sha;s['extra_summary']={'images':len(converted),'objects':sum(counts.values()),'class_counts':dict(counts),
        'note':'Train-only supplied annotations. Exact duplicates rejected; the user must ensure physical-bean groups do not overlap held-out validation.'}
    save(root,drive,s);return s['extra_summary']

def prepare(root,drive,settings):
    root,drive=Path(root),Path(drive);s=load(root)
    if int(settings['extra_synthetic'])<0 or int(settings['real_augments'])<0 or int(settings['hard_bonus'])<0 or not 0<=float(settings['hard_probability'])<=1:
        raise ValueError('Invalid training data settings')
    if s.get('prepared'):
        if s['dataset_settings']!=settings:raise ValueError('Dataset settings changed; use a new PROJECT_NAME')
        if dataset_files_digest(root/'dataset')!=s['dataset_sha']:raise ValueError('Prepared dataset changed')
        return s['dataset_summary']
    source=root/'source'
    if f.fingerprint(source)!=s['source_fingerprint']:raise ValueError('Source snapshot changed')
    focus=json.loads((root/'train_focus.json').read_text()) if (root/'train_focus.json').is_file() else {'hard_train_sources':[],'pairs':[list(p) for p in DEFAULT_PAIRS]}
    f.PAIRS=[tuple(pair) for pair in focus['pairs']]
    settings={**settings};rng=np.random.default_rng(settings['seed'])
    staging=root/'dataset_building';clean_staging(staging)
    # Copy every existing train example; preserve the old/new rehearsal mix.
    for kind in ['images','labels','masks','metadata']:
        for phase in ['train','val']:
            p=source/'dataset'/kind/phase
            if p.is_dir():shutil.copytree(p,staging/kind/phase,ignore=shutil.ignore_patterns('*.cache'))
    split=json.loads((source/'split_manifest.json').read_text())
    pool,backgrounds=f.new_cutouts(source,split,rng)
    if any(r['source_id'] not in split['train'] for r in pool):raise ValueError('Non-train cutout found')
    real_sources=[(source,split['train'],'base')]
    if (root/'extra/inputs/new_labels.json').is_file():
        extra_rows=json.loads((root/'extra/inputs/new_labels.json').read_text());extra_names=[r['image_name'] for r in extra_rows]
        more_pool,more_bg=f.new_cutouts(root/'extra',{'train':extra_names},rng);pool.extend(more_pool);backgrounds.extend(more_bg)
        real_sources.append((root/'extra',extra_names,'extra'))
    from tqdm.auto import tqdm
    for i in tqdm(range(settings['extra_synthetic']),desc='Focused copy-paste (train only)'):
        for attempt in range(20):
            try:
                rgb,mask,names,meta=f.focus_scene(pool,backgrounds,rng,size=640,hard_probability=settings['hard_probability']);break
            except RuntimeError:
                if attempt==19:raise
        # The bundled focus module has its own four-pair list; user workspace code is untouched.
        f.write_pair(staging,'train',f'boost_synth_{i:05}',rgb,mask,names,meta)
    extra_real=0
    for real_root,real_names,source_kind in real_sources:
        records={r['image_name']:r for r in json.loads((real_root/'inputs/new_labels.json').read_text())}
        for name in tqdm(real_names,desc='Real train augmentation '+source_kind):
            rgb=read_rgb(real_root/'inputs/new_images'/name);mask,names=ev.raster(records[name]['objects'],rgb.shape[:2])
            # Same image-only ROI as inference. Full training source is retained if GT would be cropped.
            crop,cm,box=f.crop_real(rgb,mask)
            count=settings['real_augments']+(settings['hard_bonus'] if name in focus['hard_train_sources'] else 0)
            for i in range(count):
                k=int(rng.integers(4));im=np.rot90(crop,k).copy();ma=np.rot90(cm,k).copy()
                if rng.random()<.5:im=im[:,::-1].copy();ma=ma[:,::-1].copy()
                im=np.clip(im.astype(float)*rng.uniform(.97,1.03)+rng.uniform(-2,2),0,255).astype(np.uint8)
                f.write_pair(staging,'train',f'boost_real_{source_kind}_{Path(name).stem}_{i:03}',im,ma,names,
                    dict(kind='boost_real',source_id=name,source_split='train',roi=box,hard_source=name in focus['hard_train_sources']))
                extra_real+=1
    staging.replace(root/'dataset')
    shutil.copytree(source/'eval_sets',root/'eval_sets')
    # Per-file equality: original held-out images/labels are immutable.
    if dataset_files_digest(root/'eval_sets')!=dataset_files_digest(source/'eval_sets'):raise ValueError('Held-out evaluation changed')
    for kind in ['images','labels']:
        a=source/'dataset'/kind/'val';b=root/'dataset'/kind/'val'
        if dataset_files_digest(a)!=dataset_files_digest(b):raise ValueError('Framework val changed')
    counts=Counter();images=0
    for label in (root/'dataset/labels/train').glob('*.txt'):
        images+=1
        for line in label.read_text().splitlines():
            if line.strip():counts[CLASSES[int(line.split()[0])]]+=1
    if any(counts[c]==0 for c in CLASSES):raise ValueError('A training class is absent')
    s.update(prepared=True,dataset_settings=settings,dataset_sha=dataset_files_digest(root/'dataset'),dataset_summary={
        'train_images':images,'added_synthetic':settings['extra_synthetic'],'added_real_augments':extra_real,
        'class_instances':dict(counts),'pairs':focus['pairs'],'note':'Existing train retained; held-out val unchanged; synthetic examples add combinations, not new physical beans.'})
    write_yaml(root);f.atomic(root/'dataset_summary.json',s['dataset_summary']);sync_file(root,drive,root/'dataset_summary.json');save(root,drive,s)
    return s['dataset_summary']

def write_yaml(root):
    root=Path(root).resolve();p=root/'data.yaml'
    p.write_text(yaml.safe_dump(dict(path=str(root/'dataset'),train='images/train',val='images/val',names=CLASSES),sort_keys=False))
    return p

def _finalize_trial(root,drive,tag,record,run_dir):
    from ultralytics.utils.torch_utils import strip_optimizer
    targets={}
    for which in ['best','last']:
        src=Path(run_dir)/'weights'/(which+'.pt')
        if not src.is_file():src=Path(root)/'progress'/tag/(which+'_resume.pt')
        if not src.is_file() and which=='best':src=Path(root)/'progress'/tag/'best_resume.pt'
        if not src.is_file():continue
        dst=Path(root)/'models'/f'{tag}_{which}.pt'
        f.verified_copy(src,dst);strip_optimizer(dst);sync_file(root,drive,dst);targets[which]=str(dst.relative_to(root))
    if 'best' not in targets:raise FileNotFoundError('No best checkpoint was saved')
    for filename in ['results.png','confusion_matrix.png','confusion_matrix_normalized.png','args.yaml']:
        src=Path(run_dir)/filename
        if src.is_file():
            dst=Path(root)/'reports/training'/tag/filename
            f.verified_copy(src,dst);sync_file(root,drive,dst)
    record.update(status='completed',candidates=targets)
    s=load(root);s['trials'][tag]=record;save(root,drive,s);return targets

def train_trial(root,drive,tag,settings,resume=False,allow_cpu=False):
    from ultralytics import YOLO
    import torch
    root,drive=Path(root),Path(drive);s=load(root)
    if not s.get('prepared'):raise ValueError('Build the training data first')
    if dataset_files_digest(root/'dataset')!=s['dataset_sha']:raise ValueError('Training data changed')
    record=s['trials'].get(tag)
    if record and record['settings']!=settings:raise ValueError('Training settings changed. Resume uses original epoch budget; use a new project for another experiment.')
    if record and record.get('status')=='completed':return record['candidates']
    if not torch.cuda.is_available() and not allow_cpu:raise RuntimeError('Select an NVIDIA GPU runtime for fine-tuning; PyTorch CUDA must be available')
    if not (drive/'prepared_latest.json').is_file() and not allow_cpu:raise ValueError('Save prepared backup before training')
    if record and not resume:raise ValueError('Trial was started. Enable RESUME_TRAINING to continue.')
    if record is None:record={'settings':settings,'status':'starting','last_completed_epoch':0};s['trials'][tag]=record;save(root,drive,s)
    model_path=root/'models/baseline.pt';resume_path=None;run_dir=root/'runs'/tag
    if record['last_completed_epoch']:
        resume_path=root/'progress'/tag/'last_resume.pt'
        if not resume_path.is_file():raise FileNotFoundError('Restore the latest progress from Drive before resuming')
        ckpt=torch.load(resume_path,map_location='cpu',weights_only=False)
        if ckpt.get('epoch',-1)<0 or ckpt.get('optimizer') is None:raise ValueError('Checkpoint is not resumable')
        reached=int(ckpt['epoch'])+1>=int(settings['epochs']);del ckpt
        if reached:return _finalize_trial(root,drive,tag,record,run_dir)
        model_path=resume_path
    model=YOLO(str(model_path),task='segment')
    baseline_model=YOLO(str(root/'models/baseline.pt'),task='segment')
    expected=sum(p.numel() for p in baseline_model.model.parameters());del baseline_model
    def checkpoint(trainer):
        if sum(p.numel() for p in trainer.model.parameters())!=expected:raise ValueError('Unexpected architecture change')
        for which in ['last','best']:
            p=Path(trainer.save_dir)/'weights'/(which+'.pt')
            if p.is_file():
                local=root/'progress'/tag/(which+'_resume.pt');f.verified_copy(p,local);sync_file(root,drive,local)
        result=Path(trainer.save_dir)/'results.csv'
        if result.is_file():
            out=root/'reports/training'/tag/'results.csv';f.verified_copy(result,out);sync_file(root,drive,out)
        now=load(root);record=now['trials'][tag];record.update(status='training',last_completed_epoch=int(trainer.epoch)+1);save(root,drive,now)
    model.add_callback('on_model_save',checkpoint)
    device='cpu' if allow_cpu and not torch.cuda.is_available() else 0
    kwargs=dict(data=str(write_yaml(root)),imgsz=64 if allow_cpu else 640,batch=settings['batch'],epochs=settings['epochs'],patience=settings['patience'],
        optimizer='AdamW',lr0=settings['lr0'],lrf=.1,warmup_epochs=1,cls=settings['cls'],seed=42,deterministic=True,
        device=device,workers=0 if allow_cpu else 2,amp=False if allow_cpu else True,compile=False,pretrained=True,
        quantize=32,distill_model=None,dis=0.,freeze=0,mask_ratio=1,overlap_mask=True,mosaic=0.,close_mosaic=0,
        mixup=0.,copy_paste=0.,degrees=0.,translate=.03,scale=.08,hsv_h=0.,hsv_s=.03,hsv_v=.06,
        fliplr=.5,flipud=.5,save=True,save_period=-1,plots=not allow_cpu,project=str(root/'runs'),name=tag,exist_ok=True)
    try:
        if resume_path:model.train(resume=True,data=str(write_yaml(root)),device=device,workers=0 if allow_cpu else 2,plots=not allow_cpu)
        else:model.train(resume=False,**kwargs)
        return _finalize_trial(root,drive,tag,load(root)['trials'][tag],Path(model.trainer.save_dir))
    except BaseException:
        now=load(root);now['trials'][tag]['status']='interrupted';save(root,drive,now);raise
    finally:
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()

def artifact_table(root):
    import pandas as pd
    root=Path(root);rows=[]
    for path in (root/'reports').glob('*/*/evaluation.json'):
        scope=path.parent.name
        if scope not in {'new_val','old_val'}:continue
        report=json.loads(path.read_text());v=report['summary']
        rows.append(dict(model=path.parent.parent.name,scope=scope,
            F1_95_class=v['F1_IoU0.95_class_aware']['micro_f1'],F1_95_geometry=v['F1_IoU0.95_class_agnostic']['micro_f1'],
            F1_50_class=v['F1_IoU0.50_class_aware']['micro_f1'],mean_IoU=v['mean_iou_per_max_count'],
            predicted=v['n_pred'],ground_truth=v['n_gt'],FP50=v['F1_IoU0.50_class_agnostic']['fp'],FN50=v['F1_IoU0.50_class_agnostic']['fn']))
    return pd.DataFrame(rows)

def evaluate_candidates(root,drive):
    root=Path(root);s=load(root);models={'baseline':root/'models/baseline.pt'}
    for tag,r in s['trials'].items():
        if r.get('status')=='completed':
            for kind,path in r['candidates'].items():models[f'{tag}_{kind}']=root/path
    for tag,path in models.items():
        for scope in ['new_val','old_val']:evaluate(root,drive,tag,path,scope)
    table=artifact_table(root);table.to_csv(root/'reports/package_comparison.csv',index=False);sync_file(root,drive,root/'reports/package_comparison.csv')
    return table

def select(root,drive,max_old_drop_pp=2.,max_geometry_drop_pp=2.):
    root=Path(root);s=load(root);table=artifact_table(root)
    indexed={(r['model'],r['scope']):r for r in table.to_dict('records')}
    base_new=indexed[('baseline','new_val')];base_old=indexed[('baseline','old_val')]
    best_score=(base_new['F1_95_class']+base_old['F1_95_class'])/2;chosen='baseline';rank=[]
    for name in sorted({r[0] for r in indexed}):
        if name.startswith('export_') or (name,'new_val') not in indexed or (name,'old_val') not in indexed:continue
        new,old=indexed[(name,'new_val')],indexed[(name,'old_val')]
        eligible=(new['F1_95_class']>=base_new['F1_95_class']-1e-12 and
            old['F1_95_class']>=base_old['F1_95_class']-max_old_drop_pp/100 and
            new['F1_95_geometry']>=base_new['F1_95_geometry']-max_geometry_drop_pp/100 and
            old['F1_95_geometry']>=base_old['F1_95_geometry']-max_geometry_drop_pp/100)
        score=(new['F1_95_class']+old['F1_95_class'])/2
        rank.append(dict(model=name,eligible=eligible,macro_F1_95=score,new_F1_95=new['F1_95_class'],old_F1_95=old['F1_95_class']))
        if eligible and score>best_score+1e-12:best_score=score;chosen=name
    source=root/'models'/(chosen+'.pt') if chosen!='baseline' else root/'models/baseline.pt'
    if not source.is_file():raise FileNotFoundError(source)
    target=root/'models/selected.pt';f.verified_copy(source,target);sync_file(root,drive,target)
    result=dict(chosen=chosen,improved=chosen!='baseline',macro_F1_95=best_score,selected_sha=f.sha(target),
        max_old_drop_pp=max_old_drop_pp,max_geometry_drop_pp=max_geometry_drop_pp,ranking=rank,
        note='Validation selection only. New val has few images; confirm on independent real data. Baseline retained if no candidate passes.')
    f.atomic(root/'selection.json',result);sync_file(root,drive,root/'selection.json');s['selection']=result;save(root,drive,s);return result

def export_fp16(root,drive,export_size=640):
    from ultralytics import YOLO
    root=Path(root);s=load(root)
    if export_size!=640:raise ValueError('This experiment fixes 640 to match baseline')
    result={}
    for tag,source in [('baseline',root/'models/baseline.pt'),('selected',root/'models/selected.pt')]:
        output=root/'exports'/tag/'best_ncnn_model';record=output.parent/'recipe.json'
        recipe={'pt_sha256':f.sha(source),'imgsz':640,'quantize':16}
        if output.exists():
            if not record.is_file() or json.loads(record.read_text())!=recipe:raise ValueError('Export source/settings changed. Keep the old export and use a new project.')
        else:
            if tag=='selected' and recipe['pt_sha256']==f.sha(root/'models/baseline.pt'):
                output.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(root/'exports/baseline/best_ncnn_model',output)
            else:
                work=root/'export_work'/tag;work.mkdir(parents=True,exist_ok=True);shutil.copy2(source,work/'best.pt')
                model=YOLO(str(work/'best.pt'),task='segment')
                try:exported=Path(model.export(format='ncnn',quantize=16,imgsz=640,batch=1,device='cpu'));output.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(exported,output)
                finally:del model;gc.collect()
            f.atomic(record,recipe)
        sync_artifact(root,drive,output);sync_file(root,drive,record)
        result[tag]=str(output.relative_to(root))
    s['exports']=result;save(root,drive,s);return result

def evaluate_exports(root,drive,max_old_drop_pp=2.,max_geometry_drop_pp=2.):
    root=Path(root);s=load(root)
    for tag,path in s['exports'].items():
        for scope in ['new_val','old_val']:evaluate(root,drive,'export_'+tag,root/path,scope)
    table=artifact_table(root);index={(r['model'],r['scope']):r for r in table.to_dict('records')}
    good=True
    for scope in ['new_val','old_val']:
        base=index[('export_baseline',scope)];candidate=index[('export_selected',scope)]
        allowance=0 if scope=='new_val' else max_old_drop_pp/100
        good &= candidate['F1_95_class']>=base['F1_95_class']-allowance-1e-12
        good &= candidate['F1_95_geometry']>=base['F1_95_geometry']-max_geometry_drop_pp/100-1e-12
    average=lambda name:np.mean([index[(name,p)]['F1_95_class'] for p in ['new_val','old_val']])
    good &= average('export_selected')>=average('export_baseline')-1e-12
    chosen='selected' if good else 'baseline'
    s['deployment_choice']=chosen;s['export_gate']={'selected_passed':bool(good),'deploy_variant':chosen,'note':'Keeps baseline FP16 if selected export regresses beyond validation guards.'};save(root,drive,s)
    table.to_csv(root/'reports/package_comparison.csv',index=False);sync_file(root,drive,root/'reports/package_comparison.csv')
    return s['export_gate'],table

def native_map(root,drive,tags=None):
    from ultralytics import YOLO
    root=Path(root);s=load(root)
    old=root/'map_data/old';(old/'images/val').mkdir(parents=True,exist_ok=True);(old/'labels/val').mkdir(parents=True,exist_ok=True)
    truth=json.loads((root/'eval_sets/old_val/labels.json').read_text())
    for record in truth:
        image=root/'eval_sets/old_val/images'/record['image_name'];h,w=read_rgb(image).shape[:2]
        if not (old/'images/val'/image.name).is_file():shutil.copy2(image,old/'images/val'/image.name)
        lines=[]
        for obj in record['objects']:
            xy=np.asarray(obj['polygon'],float)/[w,h];cid=CLASSES.index(ev.normalize(obj['class']))
            lines.append(str(cid)+' '+' '.join(f'{v:.9f}' for v in xy.reshape(-1)))
        (old/'labels/val'/(image.stem+'.txt')).write_text('\n'.join(lines)+'\n')
    oldyaml=root/'map_data/old.yaml';oldyaml.write_text(yaml.safe_dump(dict(path=str(old.resolve()),train=str((root/'dataset/images/train').resolve()),val='images/val',names=CLASSES),sort_keys=False))
    models={'baseline_pt':root/'models/baseline.pt','selected_pt':root/'models/selected.pt',
        'baseline_fp16':root/s['exports']['baseline'],'selected_fp16':root/s['exports']['selected']}
    rows=[];per_class=[]
    for tag,weight in models.items():
        if tags and tag not in tags:continue
        for scope,data in [('new_val_framework',write_yaml(root)),('old_val_framework',oldyaml)]:
            out=root/'reports/native_map'/f'{tag}_{scope}.json';signature={'weight':digest(weight),'dataset':s['dataset_sha'],'imgsz':640,'conf':.001,'mask_ratio':1,'rect':False}
            if out.is_file():
                r=json.loads(out.read_text())
                if r['signature']!=signature:raise ValueError('Stale native mAP report')
            else:
                model=YOLO(str(weight),task='segment')
                try:
                    m=model.val(data=str(data),split='val',imgsz=640,batch=1,device='cpu',workers=0,rect=False,conf=.001,iou=.7,max_det=500,
                        mask_ratio=1,overlap_mask=True,quantize=32,nms=None,augment=False,plots=False,save_json=False,save_txt=False,
                        project=str(root/'reports/native_map_runs'),name=tag+'_'+scope,exist_ok=True,verbose=False)
                    row=dict(model=tag,scope=scope,model_MiB=sum(p.stat().st_size for p in files(weight))/1024**2,
                        Mask_P=float(m.seg.mp),Mask_R=float(m.seg.mr),Mask_mAP50=float(m.seg.map50),Mask_mAP50_95=float(m.seg.map),Box_mAP50=float(m.box.map50),Box_mAP50_95=float(m.box.map))
                    pc=[dict(model=tag,scope=scope,**{'class':CLASSES[int(cid)]},Mask_AP50=float(m.seg.all_ap[i,0]),Mask_AP50_95=float(m.seg.all_ap[i].mean())) for i,cid in enumerate(m.seg.ap_class_index)]
                    r=dict(signature=signature,summary=row,per_class=pc,note='Native YOLO validator; new_val uses prepared crop images, old_val uses original images; package ROI/mask cleanup is not applied.')
                    f.atomic(out,r)
                finally:del model;gc.collect()
            sync_file(root,drive,out);rows.append(r['summary']);per_class.extend(r['per_class'])
    import pandas as pd
    table=pd.DataFrame(rows);table.to_csv(root/'reports/map_comparison.csv',index=False);pd.DataFrame(per_class).to_csv(root/'reports/map_per_class.csv',index=False)
    sync_file(root,drive,root/'reports/map_comparison.csv');sync_file(root,drive,root/'reports/map_per_class.csv');return table

def pi_package(root,drive):
    root=Path(root);s=load(root)
    if not s.get('deployment_choice'):raise ValueError('Evaluate FP16 export before packaging')
    variant=s['deployment_choice'];kit=root/'pi_packages'/('coffee_classboost_fp16_'+f.stamp());kit.mkdir(parents=True)
    tools=root/'tools/pi'
    for source,target in [('infer.py','infer.py'),('benchmark_pi.py','benchmark_pi.py'),('requirements_pi.txt','requirements.txt')]:shutil.copy2(tools/source,kit/target)
    conf=json.loads((root/'config.json').read_text())['conf']
    for name,source in [('weights',root/s['exports'][variant]),('weights_baseline',root/s['exports']['baseline'])]:
        (kit/name).mkdir();shutil.copytree(source,kit/name/'best_ncnn_model')
        f.atomic(kit/name/'inference_config.json',dict(imgsz=640,conf=conf,roi='auto',max_det=500))
    (kit/'sample_input').mkdir()
    for image in sorted((root/'eval_sets/new_val/images').iterdir()):
        if image.is_file():shutil.copy2(image,kit/'sample_input'/image.name)
    readme='''# Coffee class improvement — NCNN FP16 Pi kit

Use a working 64-bit Raspberry Pi OS / Python / PyTorch / torchvision environment.
Install requirements before offline inference. No model/dependency downloads during inference.

python -m pip install -r requirements.txt
python infer.py --input sample_input/ --weights weights/ --out outputs_selected/
python infer.py --input sample_input/ --weights weights_baseline/ --out outputs_baseline/
python benchmark_pi.py --input sample_input/ --weights weights/ --out bench_selected/ --warmup 5
python benchmark_pi.py --input sample_input/ --weights weights_baseline/ --out bench_baseline/ --warmup 5

Use new output folders each time. Both weights folders use NCNN FP16 at 640 and identical conf/ROI.
weights/ contains the validation-selected deployment model; inspect provenance.json to see whether a new trained
candidate or the baseline was retained. No accuracy or latency improvement is guaranteed.
PNG instance IDs and polygons use original EXIF-corrected coordinates. JSON class spelling uses Parchment for Day 3.
benchmark_pi.py is a warmed diagnostic: read/ROI/inference/mask/PNG included; final JSON and overlays excluded.
This kit is for local inference/benchmark; it does not include HTTP/MQTT integration or the complete competition client.
'''
    (kit/'README.md').write_text(readme)
    f.atomic(kit/'provenance.json',dict(deployment_variant=variant,training_selection=s['selection'],export_gate=s['export_gate'],
        baseline_pt_sha=s['baseline_sha'],selected_pt_sha=f.sha(root/'models/selected.pt'),precision='NCNN FP16',imgsz=640,conf=conf))
    f.atomic(kit/'checksums.json',{str(p.relative_to(kit)):f.sha(p) for p in files(kit)})
    archive=Path(shutil.make_archive(str(kit),'zip',kit.parent,kit.name));result=f.verified_copy(archive,Path(drive)/'pi_zips'/archive.name)
    s['pi_package']=result;save(root,drive,s);return result

def backup(root,drive,label='full_project'):
    root,drive=Path(root),Path(drive)
    archive=root.parent/(root.name+'_'+label+'_'+f.stamp()+'.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(root.rglob('*')):
            relative=p.relative_to(root)
            if not p.is_file() or '__pycache__' in p.parts or relative.parts[0] in {'export_work'} or p.suffix in {'.partial','.cache','.pyc'}:continue
            z.write(p,relative)
    result=f.verified_copy(archive,drive/archive.name);archive.unlink()
    result.update(project_name=root.name,dataset_sha=load(root).get('dataset_sha'))
    f.atomic(drive/(label+'_latest.json'),result);return result

def restore(root,drive,archive_path=''):
    root,drive=Path(root),Path(drive)
    if (root/'state.json').is_file():return restore_progress(root,drive)
    if archive_path.strip():archive=Path(archive_path);expected=None
    else:
        pointer=next((drive/n for n in ['full_project_latest.json','prepared_latest.json'] if (drive/n).is_file()),None)
        if pointer is None:raise FileNotFoundError('No project backup; set RESTORE_ZIP')
        info=json.loads(pointer.read_text());archive=Path(info['path']);expected=info['sha256']
    local=copy_archive(archive,root.parent/(root.name+'_restore.zip'),expected)
    if root.exists() and any(root.iterdir()):raise FileExistsError('Restore needs an empty local project folder')
    root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(local) as z:
        members=safe_members(z)
        if sum(i.file_size for i in members)>shutil.disk_usage(root).free-512*1024**2:raise OSError('Insufficient disk for restore')
        z.extractall(root)
    local.unlink();write_yaml(root)
    return restore_progress(root,drive)

def restore_progress(root,drive):
    root,drive=Path(root),Path(drive);local=load(root);p=drive/'state.json'
    if p.is_file():
        remote=json.loads(p.read_text())
        if remote.get('project_name')!=local.get('project_name') or remote.get('baseline_sha')!=local.get('baseline_sha'):raise ValueError('Drive progress belongs to another project')
        if remote.get('updated_unix',0)>local.get('updated_unix',0):
            relative=['models/baseline.pt']
            for tag,r in remote['trials'].items():
                relative.extend(['progress/'+tag+'/'+n for n in ['last_resume.pt','best_resume.pt'] if (drive/'progress'/tag/n).is_file()])
                relative.extend(r.get('candidates',{}).values())
            for name in ['selected.pt']:
                if (drive/'models'/name).is_file():relative.append('models/'+name)
            for rel in set(relative):
                if (drive/rel).is_file():f.verified_copy(drive/rel,root/rel)
            f.atomic(root/'state.json',remote);local=remote
    if local.get('prepared') and dataset_files_digest(root/'dataset')!=local['dataset_sha']:raise ValueError('Restored dataset checksum mismatch')
    return local
