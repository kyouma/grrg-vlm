"""CPU tests on synthetic data."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

import numpy as np
import pandas as pd
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


COMMON = module('training_common_test', 'common.py')
CHECK = module('training_validator_test', 'validate_data.py')
SELECT = module('training_selector_test', 'select_checkpoint.py')
PROMPTS = module('training_prompts_test', 'relabel/relabel_prompts.py')


def cli(script, *args, ok=True):
    env = os.environ.copy(); env['OMP_NUM_THREADS']='2'; env['OPENBLAS_NUM_THREADS']='2'
    env['PYTHONIOENCODING']='utf-8'
    result = subprocess.run([sys.executable,'-B',str(ROOT/script),*map(str,args)], cwd=ROOT.parent,
                            text=True,encoding='utf-8',capture_output=True,env=env,timeout=60)
    if ok: assert result.returncode == 0, result.stdout+'\n'+result.stderr
    else: assert result.returncode != 0
    return result


def dump_jsonl(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')


def prepared(root, tag='gr', split='validation', patient='patient-val'):
    (root/'images').mkdir(parents=True)
    Image.fromarray(np.arange(64,dtype=np.uint8).reshape(8,8)).save(root/'images'/(tag+'.png'))
    row=dict(image_id=tag+'.png',study_id=tag,patient_id=patient,split=split,
             W=8,H=8,side=8,top=0,left=0,findings=[dict(text='Cardiomegaly',abnormal=True,
             labels=['cardiomegaly'],boxes=[[.25,.25,.75,.75]],boxes_orig=[[.25,.25,.75,.75]],extra_boxes=[])])
    dump_jsonl(root/'annotations.jsonl',[row]);return row


@pytest.mark.parametrize('script',['train.py','generate.py','prep_padchest.py','synth_prep.py',
    'metrics_mg15.py','export_vlm.py','run_stage.py','validate_data.py','select_checkpoint.py',
    'download_assets.py','relabel/prep_relabel.py','relabel/build_synth.py','relabel/relabel.py','relabel/serve.py'])
def test_help_from_external_cwd(script):
    assert 'usage:' in cli(script,'--help').stdout.lower()


def test_native_prompt_and_box_roundtrip():
    assert COMMON.grg_prompt().startswith('Instructions:\n')
    assert 'one finding per sentence' in COMMON.grg_prompt()
    target=COMMON.grg_target([('Cardiomegaly',[[.25,.25,.75,.75]]),('No effusion',[])])
    report=COMMON.objs_to_report(COMMON.parse_objs(target))
    assert report==[('Cardiomegaly',[[250,250,750,750]]),('No effusion',[])]
    assert COMMON.box1000_to_orig([250,250,750,750],dict(W=8,H=8,side=8,top=0,left=0))==[.25,.25,.75,.75]


def test_cover_and_parse():
    pool=[dict(study_id=str(i),split='train',stems=['aort elong '+str(i)],target=['aortic elongation'],
               gold=[dict(labels=['aortic elongation'],es='Aorta elongada.',en='Elongated aorta.')]) for i in range(24)]
    query=dict(study_id='0',stems=['aort elong'],target=['aortic elongation'])
    picked=PROMPTS.Cover(pool)(query,k=16)
    assert len(picked)==16 and len({p['study_id'] for p in picked})==16
    assert '0' not in {p['study_id'] for p in picked}
    assert picked==PROMPTS.Cover(pool)(query,k=16)
    fs,errors=PROMPTS.parse('{"findings":[{"labels":["aortic elongation"],"es":"Aorta elongada.","en":"Elongated aorta."}]}',query)
    assert not errors and fs[0]['abnormal']
    _,errors=PROMPTS.parse('{"findings":[]}',query);assert errors


def test_validation_and_leak_guard(tmp_path):
    gr=tmp_path/'gr';synth=tmp_path/'synth'
    prepared(gr);prepared(synth,tag='synth',split='train',patient='other')
    g,s=CHECK.check_dataset(gr),CHECK.check_dataset(synth);CHECK.check_separation(g,s)
    s['patients']['train']={'patient-val'}
    with pytest.raises(ValueError,match='patient'):CHECK.check_separation(g,s)
    r=json.loads((gr/'annotations.jsonl').read_text());r['image_id']='../escape.png'
    dump_jsonl(gr/'annotations.jsonl',[r])
    with pytest.raises(ValueError,match='unsafe'):CHECK.check_dataset(gr)


@pytest.mark.parametrize('stage,epochs,lr,n',[('teacher','5','1e-5','2'),('s1','2','1e-5','4'),('s2','3','5e-6','4')])
def test_stage_parameters_and_no_execution(tmp_path,stage,epochs,lr,n):
    out=tmp_path/'output'
    result=cli('run_stage.py','--stage',stage,'--base-model',tmp_path/'base','--gr-data',tmp_path/'gr',
        '--synth-data',tmp_path/'synth','--s1-checkpoint',tmp_path/'s1','--output',out,'--dry-run')
    assert '--epochs '+epochs in result.stdout and '--lr '+lr in result.stdout
    assert '--nproc_per_node='+n in result.stdout
    assert ('--save_total_limit 1' in result.stdout)==(stage=='s1')
    assert not out.exists()
    cli('run_stage.py','--stage',stage,'--base-model',tmp_path/'base','--gr-data',tmp_path/'gr',
        '--synth-data',tmp_path/'synth','--s1-checkpoint',tmp_path/'s1','--output',out,'--gpus','3','--dry-run',ok=False)


def test_checkpoint_selection_rejects_test_and_missing_text(tmp_path):
    paths=[]
    for i,(cx,f1) in enumerate([(.6,.25),(.612,.283),(.59,.28)]):
        p=tmp_path/(str(i)+'.json');p.write_text(json.dumps(dict(split='validation',n_images=455,cxrfescore=[cx,.01],box_F1=f1)))
        paths.append((str(i),p))
    winner,_=SELECT.choose(paths,455);assert winner['checkpoint']=='1'
    m=json.loads(paths[1][1].read_text());m['split']='test';paths[1][1].write_text(json.dumps(m))
    with pytest.raises(ValueError):SELECT.choose(paths,455)
    with pytest.raises(KeyError):
        paths[0][1].write_text(json.dumps(dict(split='validation',n_images=455,box_F1=.9)))
        SELECT.choose([paths[0]],455)


def test_box_only_metrics_and_no_overwrite(tmp_path):
    data=tmp_path/'data';row=prepared(data)
    pred=tmp_path/'pred'
    dump_jsonl(pred/'grg_validation.jsonl',[dict(image_id=row['image_id'],prediction=COMMON.grg_target([('Cardiomegaly',row['findings'][0]['boxes'])]))])
    dump_jsonl(pred/'pg_validation.jsonl',[dict(image_id=row['image_id'],finding_idx=0,prediction=COMMON.pg_target('Cardiomegaly',row['findings'][0]['boxes']))])
    master=tmp_path/'master.csv';pd.DataFrame([dict(label='cardiomegaly',label_group='heart')]).to_csv(master,index=False)
    second=tmp_path/'second';shutil.copytree(pred,second)
    cli('metrics_mg15.py','--data',data,'--master',master,'--pred_dir',pred,second,'--no_text','--dedup')
    m=json.loads((pred/'metrics_validation.json').read_text());assert m['box_F1']==1 and m['pg_micro_iou']==1
    assert m['n_images']==1 and 'cxrfescore' not in m
    assert m['union_iou']==[1,0] and not any(k.startswith('d_') for k in m)
    assert json.loads((second/'metrics_validation.json').read_text())['box_F1']==1
    help_text=cli('metrics_mg15.py','--help').stdout
    assert not any(opt in help_text for opt in ('--cure','--ref','--variant'))
    cli('metrics_mg15.py','--data',data,'--master',master,'--pred_dir',pred,'--no_text',ok=False)


@pytest.mark.full_cpu
def test_dataset_and_collator_without_pretrained_weights(tmp_path):
    import torch
    import cv2
    from torch.utils.data import Dataset
    row=prepared(tmp_path/'data')
    source=ast.parse((ROOT/'train.py').read_text(encoding='utf-8'))
    nodes=[n for n in source.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('PadChestSFT','make_collate')]
    scope=dict(Dataset=Dataset,cv2=cv2,Image=Image,A=None,args=types.SimpleNamespace(data=str(tmp_path/'data'),img=896),
               grg_prompt=COMMON.grg_prompt,grg_target=COMMON.grg_target,pg_prompt=COMMON.pg_prompt,pg_target=COMMON.pg_target)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<dataset-collator>','exec'),scope)
    ds=scope['PadChestSFT']([row],train=False)
    assert len(ds)==2 and ds[0][0].size==(896,896)
    class Processor:
        tokenizer=types.SimpleNamespace(convert_tokens_to_ids=lambda token:99)
        def apply_chat_template(self,*a,**kw):return 'synthetic conversation'
        def __call__(self,**kw):
            return dict(input_ids=torch.tensor([[99,1,2,3,99,4,5,6,7,0]]),attention_mask=torch.tensor([[1]*9+[0]]))
    enc=scope['make_collate'](Processor())([ds[0]])
    assert enc['labels'].tolist()==[[-100]*7+[6,7,-100]]


@pytest.mark.full_cpu
def test_tiny_bf16_export(tmp_path):
    import torch
    from safetensors.torch import save_file,load_file
    src=tmp_path/'src';base=tmp_path/'base';src.mkdir();base.mkdir()
    save_file({'weight':torch.tensor([1.,2.]),'count':torch.tensor([2],dtype=torch.int64)},str(src/'model-00001-of-00001.safetensors'))
    (src/'config.json').write_text(json.dumps({'_name_or_path':str(src),'text_config':{'_name_or_path':str(base)}}))
    (src/'model.safetensors.index.json').write_text(json.dumps(dict(metadata={},weight_map={'weight':'model-00001-of-00001.safetensors','count':'model-00001-of-00001.safetensors'})))
    (base/'tokenizer_config.json').write_text(json.dumps({'name_or_path':str(base),'tokenizer_file':str(base/'tokenizer.json')}))
    (base/'tokenizer.json').write_text('{}')
    (base/'preprocessor_config.json').write_text('{}')
    cli('export_vlm.py','--ckpt',src,'--base',base,'--out',tmp_path/'export')
    weights=load_file(str(tmp_path/'export/model-00001-of-00001.safetensors'))
    assert weights['weight'].dtype==torch.bfloat16 and weights['count'].dtype==torch.int64
    exported=tmp_path/'export'
    assert json.loads((exported/'tokenizer_config.json').read_text())=={'tokenizer_file':'tokenizer.json'}
    assert json.loads((exported/'config.json').read_text())=={'text_config':{},'torch_dtype':'bfloat16','dtype':'bfloat16'}
    assert {p.name for p in exported.iterdir()}=={'config.json','model.safetensors.index.json',
        'model-00001-of-00001.safetensors','tokenizer_config.json','tokenizer.json','preprocessor_config.json'}
    config=tmp_path/'inference.json';config.write_text(json.dumps({'checkpoint':str(exported)}))
    cli('../scripts/prepare_models.py','--check','--config',config)
    cli('export_vlm.py','--ckpt',src,'--base',base,'--out',exported,ok=False)


@pytest.mark.skipif(sys.platform=='win32',reason='multiprocess image preparation targets Linux')
def test_preparation_and_teacher_pseudo_end_to_end(tmp_path):
    gr=tmp_path/'raw-gr';pc=tmp_path/'raw-pc';(gr/'PadChest_GR').mkdir(parents=True);(pc/'images/0').mkdir(parents=True)
    reports=[];master=[];meta=[]
    for i,split in enumerate(['train','train','validation','validation','test']):
        iid=f'gr{i}.png';sid=f'gr{i}';patient=f'patient{i}'
        Image.fromarray(np.arange(96,dtype=np.uint16).reshape(8,12)*500).save(gr/'PadChest_GR'/iid)
        normal=i in (1,3)
        labs=['normal'] if normal else ['cardiomegaly']
        f=dict(sentence_en='No findings.' if normal else 'Cardiomegaly.',sentence_es='Sin hallazgos.' if normal else 'Cardiomegalia.',
               abnormal=not normal,labels=[] if normal else labs,boxes=[] if normal else [[.25,.25,.75,.75]],extra_boxes=[])
        reports.append(dict(StudyID=sid,ImageID=iid,findings=[f]))
        master.append(dict(StudyID=sid,ImageID=iid,PatientID=patient,split=split,label=labs[0],label_group='heart'))
        meta.append(dict(StudyID=sid,ImageID=iid,ImageDir=0,PatientID=patient,MethodLabel='Physician',Projection='PA',
            StudyDate_DICOM=20160101,PatientBirth=1980,PatientSex_DICOM='M',Pediatric='ADULT',Report='sin hallazg .' if normal else 'cardiomegali .',
            Labels=repr(labs),LabelsLocalizationsBySentence=repr([labs])))
    for i in range(3):
        iid=f'synth{i}.png'
        Image.fromarray(np.arange(96,dtype=np.uint16).reshape(8,12)*500).save(pc/'images/0'/iid)
        meta.append(dict(meta[0],StudyID=f'synth{i}',ImageID=iid,PatientID=f'synth-patient{i}'))
    (gr/'grounded_reports_20240819.json').write_text(json.dumps(reports))
    pd.DataFrame(master).to_csv(gr/'master_table.csv',index=False)
    csv=tmp_path/'pc.csv';pd.DataFrame(meta).to_csv(csv,index=False)
    data=tmp_path/'data';D=data/'gr'
    cli('prep_padchest.py','--src',gr,'--out',D,'--workers','1')
    assert CHECK.check_dataset(D)['splits']==dict(train=2,validation=2,test=1)
    relabel=tmp_path/'relabel'
    cli('relabel/prep_relabel.py','--csv',csv,'--gr',gr,'--out',relabel)
    items=[json.loads(line) for line in (relabel/'items_new.jsonl').read_text().splitlines()]
    assert len(items)==3
    results=tmp_path/'qwen-synthetic-fixture.jsonl'
    dump_jsonl(results,[dict(study_id=x['study_id'],valid=i<2,findings=[dict(labels=['cardiomegaly'],abnormal=True,es='Cardiomegalia.',en='Cardiomegaly.')]) for i,x in enumerate(items)])
    assembled=tmp_path/'assembled'
    cli('relabel/build_synth.py','--relabel',results,'--items',relabel/'items_new.jsonl','--csv',csv,'--gr',gr,'--out',assembled)
    cli('synth_prep.py','images','--synth',assembled,'--src',pc/'images','--gr',gr,'--gr_ann',D/'annotations.jsonl',
        '--out',data/'padchest_synth_896','--workers','1')
    synthrows=[json.loads(x) for x in (data/'padchest_synth_896/annotations.jsonl').read_text().splitlines()]
    assert len(synthrows)==2 and all(r['findings'][0]['to_box'] for r in synthrows)
    preds=tmp_path/'teacher-fixture.jsonl'
    dump_jsonl(preds,[dict(image_id=r['image_id'],finding_idx=0,prediction=COMMON.pg_target('Cardiomegaly',[[.25,.25,.75,.75]])) for r in synthrows])
    cli('synth_prep.py','pseudo','--data',data,'--preds',preds)
    s=CHECK.check_dataset(data/'padchest_synth_s1');CHECK.check_separation(CHECK.check_dataset(D),s)
    assert len(s['images'])==2
    assert Image.open(data/'padchest_synth_s1/images'/synthrows[0]['image_id']).size==(896,896)
    cli('synth_prep.py','pseudo','--data',data,'--preds',preds,ok=False)


def test_fewshot_pool_uses_training_only():
    pool=[dict(study_id=str(i),split=split,stems=['aort elong'],target=['aortic elongation'],gold=[])
          for i,split in enumerate(['train','train','validation','test'])]
    query=dict(study_id='query',stems=['aort elong'],target=['aortic elongation'])
    assert {p['split'] for p in PROMPTS.Cover(pool)(query)}=={'train'}
    assert {p['split'] for p in PROMPTS.knn_fewshot(query,pool)}=={'train'}
    assert len(PROMPTS.training_pool(pool))==2
    with pytest.raises(ValueError,match='split'):
        PROMPTS.Cover([{k:v for k,v in pool[0].items() if k!='split'}])
    with pytest.raises(ValueError,match='training'):
        PROMPTS.Cover(pool[2:])


@pytest.mark.parametrize('first,second',[('train','validation'),('train','test'),('validation','test')])
def test_gr_patient_splits_are_disjoint(tmp_path,first,second):
    data=tmp_path/'data';a=prepared(data,split=first,patient='same-patient')
    b={**a,'image_id':'second.png','study_id':'second','split':second}
    (data/'images/second.png').write_bytes((data/'images'/a['image_id']).read_bytes())
    dump_jsonl(data/'annotations.jsonl',[a,b])
    with pytest.raises(ValueError,match='patient overlap'):
        CHECK.check_dataset(data)
    b['patient_id']='another-patient';dump_jsonl(data/'annotations.jsonl',[a,b])
    assert CHECK.check_dataset(data)['splits']=={first:1,second:1}


def test_box_matching_prioritizes_valid_pair_count():
    from scipy.optimize import linear_sum_assignment
    source=ast.parse((ROOT/'metrics_mg15.py').read_text(encoding='utf-8'))
    nodes=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='matched_tp']
    matrix=np.array([[.95,.60],[.60,.49]])
    scope=dict(np=np,linear_sum_assignment=linear_sum_assignment,box_iou=lambda g,p:matrix[g,p])
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<box-matching>','exec'),scope)
    assert scope['matched_tp']([0,1],[0,1])==2
    assert scope['matched_tp']([],[])==0
    matrix[:]=[[.5,.1],[.1,.5]]
    assert scope['matched_tp']([0,1],[0,1])==2
    matrix[:]=.49
    assert scope['matched_tp']([0,1],[0,1])==0


@pytest.fixture
def relabel_case(tmp_path):
    item=dict(study_id='study',image_id='image.png',target=['cardiomegaly'],
              groups=[dict(labels=['cardiomegaly'],locs=[])])
    result=dict(study_id='study',valid=True,findings=[dict(labels=['cardiomegaly'],abnormal=True,
                es='Cardiomegalia.',en='Cardiomegaly.')])
    gr=tmp_path/'gr';gr.mkdir()
    pd.DataFrame([dict(label='cardiomegaly',label_group='heart')]).to_csv(gr/'master_table.csv',index=False)
    csv=tmp_path/'metadata.csv'
    pd.DataFrame([dict(ImageID='image.png',ImageDir=0,PatientID='patient',PatientBirth=1980,
                      PatientSex_DICOM='M',StudyDate_DICOM=20160101)]).to_csv(csv,index=False)
    return item,result,csv,gr


@pytest.mark.parametrize('problem',['missing','unexpected','duplicate_result','duplicate_item','duplicate_image',
    'boolean','abnormal','labels','empty_text','all_rejected'])
def test_relabel_builder_rejects_invalid_inputs(tmp_path,relabel_case,problem):
    item,result,csv,gr=relabel_case
    items=[item];results=[result]
    if problem=='missing': items.append({**item,'study_id':'missing','image_id':'missing.png'})
    elif problem=='unexpected': results.append({**result,'study_id':'extra'})
    elif problem=='duplicate_result': results.append(result)
    elif problem=='duplicate_item': items.append(item)
    elif problem=='duplicate_image':
        items.append({**item,'study_id':'second'});results.append({**result,'study_id':'second'})
    elif problem=='boolean': result['valid']='true'
    elif problem=='abnormal': result['findings'][0]['abnormal']=False
    elif problem=='labels': result['findings'][0]['labels']=['unknown']
    elif problem=='empty_text': result['findings'][0]['en']=' '
    elif problem=='all_rejected': result['valid']=False
    inputs=tmp_path/'items.jsonl';responses=tmp_path/'results.jsonl';out=tmp_path/'assembled'
    dump_jsonl(inputs,items);dump_jsonl(responses,results)
    cli('relabel/build_synth.py','--items',inputs,'--relabel',responses,'--csv',csv,'--gr',gr,'--out',out,ok=False)
    assert not out.exists()


def test_relabel_builder_accounts_for_rejected_results(tmp_path,relabel_case):
    item,result,csv,gr=relabel_case
    inputs=tmp_path/'items.jsonl';responses=tmp_path/'results.jsonl';out=tmp_path/'assembled'
    dump_jsonl(inputs,[item,{**item,'study_id':'rejected','image_id':'rejected.png'}])
    dump_jsonl(responses,[result,dict(study_id='rejected',valid=False)])
    cli('relabel/build_synth.py','--items',inputs,'--relabel',responses,'--csv',csv,'--gr',gr,'--out',out)
    reports=json.loads((out/'grounded_reports_synth.json').read_text(encoding='utf-8'))
    assert len(reports)==1 and reports[0]['StudyID']=='study'
    assert reports[0]['findings'][0]['sentence_en']=='Cardiomegaly.'


def test_relabel_builder_preserves_distinct_findings_with_same_label(tmp_path,relabel_case):
    item,result,csv,gr=relabel_case
    result['findings'].append({**result['findings'][0],'en':'Enlarged cardiac silhouette.'})
    inputs=tmp_path/'items.jsonl';responses=tmp_path/'results.jsonl';out=tmp_path/'assembled'
    dump_jsonl(inputs,[item]);dump_jsonl(responses,[result])
    cli('relabel/build_synth.py','--items',inputs,'--relabel',responses,'--csv',csv,'--gr',gr,'--out',out)
    reports=json.loads((out/'grounded_reports_synth.json').read_text(encoding='utf-8'))
    assert len(reports[0]['findings'])==2
    assert [f['labels'] for f in reports[0]['findings']]==[['cardiomegaly'],['cardiomegaly']]


@pytest.mark.parametrize('missing',['tokenizer_config.json','tokenizer.model','processor_config.json'])
def test_export_checks_required_groups_before_writing(tmp_path,missing):
    src=tmp_path/'src';base=tmp_path/'base';out=tmp_path/'out';src.mkdir();base.mkdir()
    (src/'config.json').write_text('{}')
    (src/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'shard.safetensors'}}))
    (src/'shard.safetensors').write_bytes(b'not loaded')
    for name in ('tokenizer_config.json','tokenizer.model','processor_config.json'):
        if name != missing: (base/name).write_text('{}')
    error=cli('export_vlm.py','--ckpt',src,'--base',base,'--out',out,ok=False)
    assert missing in error.stderr and not out.exists()


def test_teacher_boxes_intersect_non_square_image(tmp_path):
    source=tmp_path/'padchest_synth_896';out=tmp_path/'padchest_synth_s1'
    row=prepared(source,split='train');row.update(W=100,H=50,side=100,left=0,top=25)
    row['findings']=[dict(text=text,abnormal=True,labels=['synthetic'],boxes=[],boxes_orig=[],
                          extra_boxes=[],to_box=True) for text in ('First finding','Second finding')]
    dump_jsonl(source/'annotations.jsonl',[row])
    padding=[.05,0,.60,.25]
    preds=tmp_path/'teacher.jsonl'
    dump_jsonl(preds,[dict(image_id=row['image_id'],finding_idx=i,prediction=COMMON.pg_target(f['text'],boxes))
                      for i,(f,boxes) in enumerate(zip(row['findings'],[[padding],[padding,[.1,.1,.5,.5],[.5,.5,.8,.65]]]))])
    cli('synth_prep.py','pseudo','--data',tmp_path,'--preds',preds)
    assert CHECK.check_dataset(out)['splits']=={'train':1}
    first,second=json.loads((out/'annotations.jsonl').read_text())['findings']
    assert first==row['findings'][0]
    assert second=={**row['findings'][1],'boxes':[[.1,.25,.5,.5],[.5,.5,.8,.65]],
                   'boxes_orig':[[.1,0,.5,.5],[.5,.5,.8,.8]]}
