"""Exclusive E4 sequential runner, gated by the frozen 09D resource decision.

Default is READ-ONLY. --execute requires a viable, reviewed extended plan.
It never starts E1/E2/E3, EfficientNet or Test evaluation.
"""
import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
from src.classification.fixed_dataset import FixedPartitions,sha256,read_csv
from src.classification.experiment import load_checkpoint,save_json
from run_thesis_training import atomic_json,atomic_text,pid_alive

BASE=ROOT/'models/runs/tesis_09D/definitive'
PLAN=ROOT/'docs/tesis/experimental_plan_extended.json'
ANCHOR=None


def utc():
    return datetime.now(timezone.utc).isoformat()


def plan_and_checks():
    p=json.loads(PLAN.read_text(encoding='utf-8'))
    for path,digest in p['code_sha256'].items():
        if sha256(ROOT/path)!=digest: raise ValueError('Extended source changed: '+path)
    if sha256(ROOT/p['original_code_archive'])!=p['original_code_archive_sha256']:
        raise ValueError('Original code backup changed')
    preserved=json.loads((ROOT/p['preservation_manifest']).read_text(encoding='utf-8'))
    for path,digest in preserved['pre_09D_protected_sha256'].items():
        wanted=p['code_sha256'][path] if path=='src/classification/architectures.py' else digest
        if sha256(ROOT/path)!=wanted: raise ValueError('Protected original artifact changed: '+path)
    for path,digest in preserved['original_source_sha256'].items():
        if sha256(ROOT/preserved['preserved_directory']/path)!=digest:
            raise ValueError('Original source copy changed: '+path)
    if shutil.disk_usage(ROOT).free < p['minimum_free_disk_bytes']+p['estimated_remaining_disk_bytes']:
        raise RuntimeError('Insufficient storage margin above protected 25 GiB reserve')
    import importlib.metadata
    for name,version in p['dependencies'].items():
        if importlib.metadata.version(name)!=version: raise RuntimeError('Dependency changed: '+name)
    if sha256(p['weights']['cache'])!=p['weights']['sha256']:
        raise ValueError('Official ResNet18 weights missing or changed')
    parts=FixedPartitions(grouped_dir=ROOT/'dataset_grouped')
    if parts.manifest_sha256!=p['manifest_sha256'] or parts.split_seed!=42:
        raise ValueError('Frozen dataset mismatch')
    if [len(parts.rows[s]) for s in ('train','val','test')]!=[1881,405,405]:
        raise ValueError('Unexpected split size')
    if [(r['id'],r['seed']) for r in p['additional_runs']]!=[(f'E4_S{s}',s) for s in (42,43,44)]:
        raise ValueError('Runner accepts only E4_S42/E4_S43/E4_S44')
    return p,parts


def require_execution_permission(plan,now=None):
    if not plan['viability']['approved_for_execution']:
        raise RuntimeError('09D NO-GO: three ResNet18 runs exceed the six-hour resource budget. Keep the original nine runs. A new documented resource review is required; no force override is implemented.')
    if (now or datetime.now(timezone.utc))>=datetime.fromisoformat(plan['experimental_close_deadline_utc']):
        raise RuntimeError('First-24-hour experimental closure deadline has passed')


def train_command(seed,out):
    import re
    if seed not in (42,43,44) or out.resolve().parent!=BASE.resolve() or not re.fullmatch(f'E4_S{seed}(_attempt[0-9]+)?',out.name):
        raise ValueError('Only E4 seeds and isolated output directories are allowed')
    return [sys.executable,'-B','-u','src/classification/train.py','--arch','resnet18',
            '--manifest','docs/tesis/split_manifest.csv','--grouped-dir','dataset_grouped',
            '--train-seed',str(seed),'--epochs','30','--batch','32','--lr','0.001',
            '--workers','0','--device','cpu','--run-dir',out.relative_to(ROOT).as_posix()]


def save(state):
    global ANCHOR
    if ANCHOR is not None:
        now=time.perf_counter()
        state['active_seconds']+=now-ANCHOR
        ANCHOR=now
    state['updated_utc']=utc()
    atomic_json(BASE/'execution_state_extended.json',state)
    s=io.StringIO(newline='')
    fields=['id','seed','attempt','status','phase','epochs_completed','run_dir','started_utc','finished_utc','checkpoint_sha256','best_epoch','best_val_acc','failure_reason']
    writer=csv.DictWriter(s,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
    writer.writeheader()
    writer.writerows(state['attempts'])
    atomic_text(BASE/'training_runs_extended.csv',s.getvalue())


def run_child(argv,log,record,state,plan):
    # A watcher caps active compute and supports a durable external STOP_REQUESTED file.
    stopped=[]
    done=threading.Event()
    wall=time.perf_counter()
    budget=plan['active_compute_budget_seconds']-state['active_seconds']
    with log.open('x',encoding='utf-8') as stream:
        stream.write('COMMAND '+subprocess.list2cmdline(argv)+'\n')
        stream.flush()
        child=subprocess.Popen(argv,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                               text=True,encoding='utf-8',errors='replace',bufsize=1,
                               env={**os.environ,'PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONIOENCODING':'utf-8'})
        record['child_pid']=child.pid
        save(state)
        def watch():
            while not done.wait(1):
                reason=None
                if (BASE/'STOP_REQUESTED').exists(): reason='Operator STOP_REQUESTED'
                if time.perf_counter()-wall>=budget: reason='Six-hour active compute budget reached'
                if datetime.now(timezone.utc)>=datetime.fromisoformat(plan['experimental_close_deadline_utc']): reason='24-hour closure deadline reached'
                if shutil.disk_usage(ROOT).free<plan['minimum_free_disk_bytes']: reason='Protected free disk reserve reached'
                if reason and child.poll() is None:
                    stopped.append(reason)
                    child.terminate()
                    return
        thread=threading.Thread(target=watch,daemon=True)
        thread.start()
        try:
            import ast
            for line in child.stdout:
                stream.write(line)
                stream.flush()
                print(line,end='',flush=True)
                if line.startswith("{'epoch':"):
                    record['epochs_completed']=ast.literal_eval(line)['epoch']
                    os.fsync(stream.fileno())
                    save(state)
            code=child.wait()
            if stopped: raise RuntimeError(stopped[0])
            if code: raise subprocess.CalledProcessError(code,argv)
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise
        finally:
            done.set()
            thread.join()
            child.stdout.close()
            record['child_pid']=None
            save(state)


def verify(record,parts):
    out=ROOT/record['run_dir']
    h=read_csv(out/'history.csv')
    if [int(r['epoch']) for r in h]!=list(range(1,31)):
        raise ValueError('Expected exactly 30 epochs')
    model,cfg,ck=load_checkpoint(out/'best.pt','cpu')
    expected={'arch':'resnet18','train_seed':record['seed'],'split_seed':42,'epochs':30,'batch':32,'lr':.001,
              'workers':0,'device':'cpu','pretrained':True,'smoke_test':False,'test_evaluated':False,
              'manifest_sha256':parts.manifest_sha256,'optimizer':'Adam','class_weight_counts_full_train':[666,1215],
              'class_weights':[1881/(2*666),1881/(2*1215)],'selection_metric':'val_acc','tie_break':'earliest_epoch',
              'input_size':224,'color':'rgb','normalize':'imagenet','eval_resize':256,'eval_center_crop':True,
              'scheduler':{'name':'ReduceLROnPlateau','mode':'max','patience':2,'factor':.5}}
    for key,value in expected.items():
        if cfg.get(key)!=value: raise ValueError('Checkpoint mismatch: '+key)
    for split,key in [('train','used_train_paths'),('val','used_validation_paths')]:
        if cfg[key]!=[r['ruta_relativa'] for r in parts.rows[split]]:
            raise ValueError('Split membership mismatch')
    best=max(h,key=lambda r:float(r['val_acc']))
    if ck['epoch']!=int(best['epoch']) or ck['val_acc']!=float(best['val_acc']):
        raise ValueError('Selection/tie rule mismatch')
    if sum(p.numel() for p in model.parameters())!=11177538 or not all(p.requires_grad for p in model.parameters()):
        raise ValueError('Parameter count/fine-tuning mismatch')
    from src.classification.classifier import AppleClassifier
    AppleClassifier(str(out/'best.pt'),device='cpu')
    for name in ['curves.png','training_summary.json','best_config.json']:
        if not (out/name).is_file(): raise ValueError('Missing '+name)
    summary=json.loads((out/'training_summary.json').read_text(encoding='utf-8'))
    if summary['epochs_completed']!=30 or summary['best_epoch']!=ck['epoch'] or summary['test_evaluated']:
        raise ValueError('Final training summary incomplete; stop for review, never repeat a 30-epoch history automatically')
    record.update(epochs_completed=30,best_epoch=ck['epoch'],best_val_acc=ck['val_acc'],checkpoint_sha256=sha256(out/'best.pt'))


def execute(plan,parts):
    global ANCHOR
    BASE.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (BASE/'executor.lock').open('a+b') as lock:
        lock.seek(0,2)
        if lock.tell()==0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        statefile=BASE/'execution_state_extended.json'
        if statefile.exists():
            state=json.loads(statefile.read_text(encoding='utf-8'))
            if state['plan_sha256']!=sha256(PLAN): raise RuntimeError('Plan changed during execution')
        else:
            if any(BASE.glob('E4_*')): raise RuntimeError('Existing result folders without ledger; refusing overwrite')
            state={'created_utc':utc(),'plan_sha256':sha256(PLAN),'active_seconds':0,'test_evaluated':False,
                   'attempts':[{'id':f'E4_S{s}','seed':s,'attempt':1,'status':'pendiente','phase':'pendiente','epochs_completed':0} for s in (42,43,44)]}
        ANCHOR=time.perf_counter()
        state.update(executor_status='en_ejecucion',executor_pid=os.getpid())
        save(state)
        record=None
        try:
            for seed in (42,43,44):
                require_execution_permission(plan)
                plan_and_checks()
                if (BASE/'STOP_REQUESTED').exists(): raise RuntimeError('STOP_REQUESTED: no new run will start')
                record=[r for r in state['attempts'] if r['seed']==seed][-1]
                if record['status']=='completada':
                    for path,digest in record['artifact_sha256'].items():
                        if sha256(ROOT/path)!=digest: raise ValueError('Completed artifact changed: '+path)
                    continue
                if pid_alive(record.get('child_pid')): raise RuntimeError('Prior child may still be running')
                out=ROOT/record['run_dir'] if record.get('run_dir') else None
                complete_history=bool(out and (out/'history.csv').is_file() and [int(r['epoch']) for r in read_csv(out/'history.csv')]==list(range(1,31)))
                if out and not complete_history:
                    record.update(status='fallida',phase='interrumpida',finished_utc=utc(),failure_reason=record.get('failure_reason') or 'Prior execution interrupted; original cause unknown; preserved without resume')
                    record={'id':f'E4_S{seed}','seed':seed,'attempt':record['attempt']+1,'status':'pendiente','phase':'pendiente','epochs_completed':0}
                    state['attempts'].append(record)
                    save(state)
                    out=None
                remaining=plan['viability']['per_run_planning_seconds']*(3-(seed-42))
                if not complete_history and state['active_seconds']+remaining>plan['active_compute_budget_seconds']:
                    raise RuntimeError('Insufficient remaining compute budget; stop rather than reduce epochs')
                if datetime.now(timezone.utc)+timedelta(seconds=remaining)>datetime.fromisoformat(plan['experimental_close_deadline_utc']):
                    raise RuntimeError('Insufficient wall time to finish before the 24-hour closure')
                if not complete_history:
                    suffix='' if record['attempt']==1 else f"_attempt{record['attempt']:02d}"
                    out=BASE/(record['id']+suffix)
                    if out.exists(): raise FileExistsError(out)
                    control=BASE/(record['id']+suffix+'_logs')
                    control.mkdir(exist_ok=False)
                    argv=train_command(seed,out)
                    record.update(status='iniciada',phase='entrenamiento',started_utc=utc(),
                                  run_dir=out.relative_to(ROOT).as_posix(),command=subprocess.list2cmdline(argv))
                    save_json(control/'launch.json',record)
                    save(state)
                    run_child(argv,control/'console.log',record,state,plan)
                record.update(status='iniciada',phase='verificacion')
                save(state)
                verify(record,parts)
                # No evaluation of Test exists in this runner. Independent validation is the only option.
                ev=out/'eval_val_best'
                index=1
                while ev.exists() and not all((ev/n).is_file() for n in ['metrics.json','predictions.csv','evaluation_config.json','confusion_matrix.png']):
                    index+=1
                    ev=out/f'eval_val_best_attempt{index:02d}'
                if not ev.exists():
                    argv=[sys.executable,'-B','-u','src/classification/evaluate.py','--checkpoint',str(out/'best.pt'),
                          '--manifest','docs/tesis/split_manifest.csv','--grouped-dir','dataset_grouped',
                          '--split','val','--device','cpu','--batch','32','--output-dir',str(ev)]
                    record['validation_command']=subprocess.list2cmdline(argv)
                    log=out/(ev.name+'_console.log')
                    if log.exists(): log=out/(ev.name+f'_{time.time_ns()}_console.log')
                    run_child(argv,log,record,state,plan)
                metrics=json.loads((ev/'metrics.json').read_text(encoding='utf-8'))
                if metrics['split']!='val' or metrics['samples']!=405 or metrics['checkpoint_sha256']!=record['checkpoint_sha256']:
                    raise ValueError('Independent validation mismatch')
                record.update(status='completada',phase='verificada',finished_utc=utc(),
                              val_f1_macro=metrics['f1_macro'],val_recall_rotten=metrics['per_class']['rotten']['recall'],test_evaluated=False)
                record['artifact_sha256']={p.relative_to(ROOT).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='execution_record.json'}
                save_json(out/'execution_record.json',record)
                save(state)
            state.update(executor_status='completada',executor_pid=None)
            save(state)
        except BaseException as exc:
            if record and record['status']!='completada' and not pid_alive(record.get('child_pid')):
                record.update(status='fallida',finished_utc=utc(),failure_reason=f'{type(exc).__name__}: {exc}')
            state.update(executor_status='detenida',executor_pid=None,last_error=f'{type(exc).__name__}: {exc}')
            save(state)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='Execute only after an approved 09D resource decision')
    args=parser.parse_args()
    os.chdir(ROOT)
    plan,parts=plan_and_checks()
    if args.execute:
        require_execution_permission(plan)  # Gate before creating state/output folders or starting any child.
        execute(plan,parts)
    else:
        print(json.dumps({'check_only':True,'technical_preflight':'passed','execution_permitted':plan['viability']['approved_for_execution'],
                          'recommendation':plan['recommendation'],'additional_runs':['E4_S42','E4_S43','E4_S44'],
                          'no_training_started':True},indent=2,ensure_ascii=False))
