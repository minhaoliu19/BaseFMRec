"""Portable FP32 experiment runner: complete epochs, strict numerics, resumable.

No tuner import (and therefore no implicit CUDA_LAUNCH_BLOCKING). The FMRec
objective and sampling implementation are retained. Test evaluation is opt-in,
after all requested validation-selected checkpoints have been frozen.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import hashlib
import importlib.metadata
import json
import math
import numbers
import platform
import random
import statistics
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import Att_FM_model, create_model_FM
from stable_optimizer import CPUAdam
from full_sequence_data import full_train_loader, load_full_dataset
from trainer import forward_batch, hrs_and_ndcgs_k
from utils import ValDataset, TestDataset

ROOT=Path(__file__).resolve().parents[1]
MODES=('baseline',)
SOURCE_FILES=('src/main.py','src/server_train.py','src/model.py','src/fmrec.py',
              'src/full_sequence_data.py','src/utils.py','src/trainer.py','src/stable_optimizer.py')


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def atomic_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temporary);temporary.replace(path)


def load_checkpoint(path):
    # Runner-owned checkpoints include numpy/Python RNG states.
    return torch.load(path,map_location='cpu',weights_only=False)


def cpu_model_state(model):
    """Keep an immutable best-model snapshot, separate from live parameters."""
    return {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}


def restore_committed_best(directory, latest, signature):
    """latest.pt is the commit point for model, optimizer, RNG and selection.

    A crash between writing best.pt and latest.pt can leave best.pt one epoch
    ahead. Restore the best payload committed with latest before continuing.
    """
    path=Path(directory)/'best.pt'
    committed=latest.get('best_checkpoint')
    best=committed if committed is not None else load_checkpoint(path)
    if best.get('signature')!=signature:
        raise ValueError('Best checkpoint protocol mismatch')
    epoch=best.get('epoch')
    if type(epoch) is not int or not 0<=epoch<=latest['next_epoch']:
        raise ValueError('Best checkpoint is ahead of committed training state; legacy checkpoint cannot resume safely')
    if committed is not None:
        atomic_save(path,best)
    return best


def digest(path):
    hasher=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):hasher.update(chunk)
    return hasher.hexdigest()


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available():raise ValueError('CUDA checkpoint requires CUDA for exact resume')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def validate_config(config):
    allowed=set(json.loads((ROOT/'configs/server_paper128.json').read_text(encoding='utf-8')))
    required=allowed-{'layer_norm_impl'}
    if not required<=set(config) or set(config)-allowed:raise ValueError('Config keys mismatch: '+str(set(config)^allowed))
    if config.get('layer_norm_impl','manual') not in ('manual','native'):raise ValueError('Invalid layer_norm_impl')
    for key,value in config.items():
        if key not in ('sampling_method','layer_norm_impl') and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)):
            raise ValueError(key+' must be a finite numeric value')
    for key in ('hidden_size','max_len','batch_size','eval_batch_size','epochs','patience','sample_N','decay_step','min_epochs','num_blocks'):
        if not isinstance(config[key],int) or config[key]<1:raise ValueError(key+' must be a positive integer')
    if type(config['last']) is not int or config['last']<0:raise ValueError('last must be a nonnegative integer')
    if config['hidden_size']%4:raise ValueError('hidden_size must be divisible by four attention heads')
    if not 1<=config['num_blocks']-config['last']<=config['num_blocks']:
        raise ValueError('num_blocks-last must name an existing reconstruction layer')
    if not 1<=config['min_epochs']<=config['epochs']:raise ValueError('Invalid min_epochs')
    if config['lr']<=0 or config['grad_clip_value']<0:raise ValueError('Invalid lr/clip')
    if not 0<config['eps']<1 or not 0<config['eps_reverse']<1:raise ValueError('Invalid flow time range')
    for key in ('dropout','emb_dropout'):
        if not 0<=config[key]<1:raise ValueError('Invalid '+key)
    if config['weight_decay']<0 or config['mask_ratio']<0 or config['lambda_uncertainty']<0 or config['gamma']<=0 or config['s_logNorm']<0 or config['Loss_Alpha']<0 or config['Loss_Beta']<0:
        raise ValueError('Invalid decay/reconstruction/noise/sampling settings')
    if config['sampling_method'] not in ('mode','uniform','logit_normal','cosmap'):
        raise ValueError('Invalid sampling_method')


def validate_data(data):
    if not {'train','val','test','smap'}<=set(data):raise ValueError('Missing dataset split/map')
    users=set(data['train']);items=len(data['smap'])
    if not users or set(data['val'])!=users or set(data['test'])!=users:raise ValueError('User split mismatch')
    if items<20:raise ValueError('At least 20 catalog items are needed for HR@20')
    for user in users:
        if len(data['train'][user])<2:raise ValueError('Training history shorter than two: '+str(user))
        for split in ('train','val','test'):
            sequence=data[split][user]
            if split!='train' and len(sequence)!=1:raise ValueError('Expected one next-item target')
            if any(not isinstance(item,numbers.Integral) or not 1<=item<=items for item in sequence):
                raise ValueError('Invalid item ID in '+split)
    return dict(users=len(users),items=items,train_examples=sum(len(s)-1 for s in data['train'].values()))


def catalog_signature(data):
    """Source-item identity and runtime ID mapping, independent of dict order."""
    entries=sorted((type(k).__module__,type(k).__qualname__,repr(k),int(v))
                   for k,v in data['smap'].items())
    return hashlib.sha256(json.dumps(entries,ensure_ascii=False).encode('utf-8')).hexdigest()


def model_args(config,data,mode,seed,device):
    if mode not in MODES:raise ValueError('Unknown mode')
    values=dict(config,dataset='ml-100k',random_seed=seed,device=device,item_num=len(data['smap'])+1,
                user_num=len(data['train'])+1,interest_lifecycle=0,
                catalog_signature=catalog_signature(data))
    return SimpleNamespace(**values)


def build_model(args):
    if getattr(args,'interest_lifecycle',0):
        raise ValueError('FMRec baseline cannot contain lifecycle injection')
    seed_all(args.random_seed)
    model=Att_FM_model(create_model_FM(args),args).to(args.device)
    implementation=getattr(args,'layer_norm_impl','manual')
    if implementation not in ('manual','native'):raise ValueError('Invalid layer_norm_impl')
    for module in model.modules():
        if hasattr(module,'variance_epsilon') and hasattr(module,'impl'):module.impl=implementation
    return model


def shared_hash(model):
    hasher=hashlib.sha256()
    for name,value in model.state_dict().items():
        if not name.startswith('interest_lifecycle.'):
            hasher.update(name.encode());hasher.update(value.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def eval_loader(data,args,split):
    dataset=(ValDataset(data['train'],data['val'],args.max_len,False) if split=='val' else
             TestDataset(data['train'],data['val'],data['test'],args.max_len,False))
    return DataLoader(dataset,batch_size=args.eval_batch_size,shuffle=False,num_workers=0,
        pin_memory=args.device=='cuda',collate_fn=None)


def evaluate(model,loader,args):
    previous=rng_state();was_training=model.training
    try:
        seed_all(args.random_seed+10000);model.eval()
        sums={f'{metric}@{k}':0. for metric in ('HR','NDCG') for k in (5,10,20)};users=0
        with torch.no_grad():
            for batch in loader:
                batch=[value.to(args.device) for value in batch]
                representation=forward_batch(model,batch)[1];scores=model.fm_rep_pre(representation)
                if not torch.isfinite(scores).all():raise FloatingPointError('Non-finite evaluation scores')
                metrics=hrs_and_ndcgs_k(scores,batch[1],[5,10,20]);count=batch[1].size(0);users+=count
                for key,value in metrics.items():sums[key]+=value*count
        if users!=len(loader.dataset):raise RuntimeError('Incomplete evaluation')
        return {key:value/users*100 for key,value in sums.items()}
    finally:
        model.train(was_training);restore_rng(previous)


def finite_or_raise(named_values,label):
    values=[(name,value) for name,value in named_values if value is not None]
    if values and not torch.stack([torch.isfinite(value).all() for _,value in values]).all():
        bad=[name for name,value in values if not torch.isfinite(value).all()]
        confirmed=[name for name,value in values if not torch.isfinite(value.detach().cpu()).all()]
        if not confirmed:
            raise RuntimeError(label+': CUDA numerical check disagrees with CPU copy; GPU execution is unreliable. Reported: '+', '.join(bad))
        raise FloatingPointError(label+': '+', '.join(confirmed))


def check_optimizer_state(optimizer, phase):
    """Adam can overflow its squared-gradient state while all weights are finite."""
    by_device={};variances=[]
    for index,state in enumerate(optimizer.state.values()):
        for key,value in state.items():
            if torch.is_tensor(value):
                name=f'optimizer.state[{index}].{key}'
                by_device.setdefault(value.device,[]).append((name,value))
                if key in ('exp_avg_sq','max_exp_avg_sq'):variances.append((name,value))
    for values in by_device.values():finite_or_raise(values,phase+' optimizer state')
    variance_devices={}
    for name,value in variances:variance_devices.setdefault(value.device,[]).append((name,value))
    for values in variance_devices.values():
        if not torch.stack([(value>=0).all() for _,value in values]).all():
            bad=[name for name,value in values if (value<0).any()]
            confirmed=[name for name,value in values if (value.detach().cpu()<0).any()]
            if not confirmed:
                raise RuntimeError(phase+' CUDA Adam-state comparison disagrees with CPU copy; GPU execution is unreliable')
            raise FloatingPointError(phase+' negative Adam squared-gradient state: '+', '.join(confirmed))


def save_numerical_failure(directory,model,optimizer,batch,args,details,error):
    directory=Path(directory)
    record=dict(error=str(error),details=details,args=vars(args),
        note='Diagnostic only, never resume from this snapshot. No batch skipped or nonfinite value replaced.')
    atomic_json(directory/'numerical_failure.json',record)
    def cpu_copy(value):
        if torch.is_tensor(value):return value.detach().cpu().clone()
        if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [cpu_copy(v) for v in value]
        return value
    try:
        snapshot=dict(record=record,model_state_dict=cpu_copy(model.state_dict()),
            optimizer=cpu_copy(optimizer.state_dict()),batch=cpu_copy(batch),
            gradients={n:cpu_copy(p.grad) for n,p in model.named_parameters() if p.grad is not None})
        atomic_save(directory/'numerical_failure_snapshot.pt',snapshot)
    except Exception as dump_error:
        record['snapshot_error']=str(dump_error)
        atomic_json(directory/'numerical_failure.json',record)


def update(model,batch,optimizer,args,diagnostics=None):
    if diagnostics is not None:diagnostics['phase']='forward'
    batch=[value.to(args.device) for value in batch];optimizer.zero_grad(set_to_none=True)
    reconstruction,rep,_,_,fm_loss,_=forward_batch(model,batch,True)
    ce=model.loss_fm_ce(rep,batch[1])
    if diagnostics is not None:
        diagnostics['phase']='loss_components'
        diagnostics['loss_components']={name:(float(value.detach()) if torch.isfinite(value) else str(float(value.detach())))
            for name,value in [('flow_mse',fm_loss),('recommendation_ce',ce),('history_reconstruction',reconstruction)]}
    finite_or_raise([('flow_mse',fm_loss),('recommendation_ce',ce),('history_reconstruction',reconstruction)],
                    'Non-finite baseline loss component')
    loss=fm_loss+args.Loss_Alpha*ce+args.Loss_Beta*reconstruction
    if not torch.isfinite(loss):raise FloatingPointError('Non-finite loss; no batch skipped')
    if diagnostics is not None:diagnostics['phase']='backward'
    loss.backward()
    finite_or_raise([(name,p.grad) for name,p in model.named_parameters()],'Non-finite gradient before update')
    if not isinstance(optimizer,CPUAdam) and args.grad_clip_value>0:
        torch.nn.utils.clip_grad_value_(model.parameters(),args.grad_clip_value)
    if diagnostics is not None:diagnostics['phase']='optimizer_state_before_update'
    check_optimizer_state(optimizer,'Before update')
    if diagnostics is not None:diagnostics['phase']='optimizer_step'
    optimizer.step()
    if diagnostics is not None:diagnostics['phase']='optimizer_state_after_update'
    check_optimizer_state(optimizer,'After update')
    finite_or_raise(list(model.named_parameters()),'Non-finite parameter after update')
    return float(loss.detach()),batch[1].size(0)


def make_optimizer(model,args,backend):
    if backend=='cpu':return CPUAdam(model.parameters(),lr=args.lr,weight_decay=args.weight_decay,clip_value=args.grad_clip_value)
    return torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=args.weight_decay,foreach=False)


def train_one(data,args,directory,backend,signature,stop_after=None,train_loader=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    args.optimizer_backend=backend
    model=build_model(args);initial_hash=shared_hash(model)
    optimizer=make_optimizer(model,args,backend)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,args.decay_step,args.gamma)
    # Enumerate every paper training prefix lazily, without duplicate prefix storage.
    loader=(train_loader if train_loader is not None else
            full_train_loader(data,args))
    validation=eval_loader(data,args,'val')
    history=[];best=-math.inf;bad=0;first=0;best_saved=None
    latest=directory/'latest.pt'
    if latest.exists():
        saved=load_checkpoint(latest)
        if saved['signature']!=signature or saved['initial_shared_hash']!=initial_hash:
            raise ValueError('Resume experiment/config/source mismatch; use a new output')
        model.load_state_dict(saved['model_state_dict'],strict=True);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);history=saved['history'];best=saved['best_score']
        bad=saved['bad_epochs'];first=saved['next_epoch'];restore_rng(saved['rng'])
        best_saved=restore_committed_best(directory,saved,signature)
        if best_saved['validation']['NDCG@20']!=best:
            raise ValueError('Committed best score disagrees with resume state')
        atomic_json(directory/'history.json',history)
    completed_now=0
    for epoch in range(first,args.epochs):
        if epoch>=args.min_epochs and bad>=args.patience:break
        if stop_after is not None and completed_now>=stop_after:break
        model.train();total=0.;seen=0;started=time.monotonic()
        for index,batch in enumerate(loader):
            atomic_json(directory/'status.json',dict(state='training',epoch=epoch+1,batch=index+1,batches=len(loader),pid=os.getpid()))
            details=dict(epoch=epoch+1,batch=index+1)
            try:
                loss,count=update(model,batch,optimizer,args,diagnostics=details)
            except (FloatingPointError,RuntimeError) as error:
                save_numerical_failure(directory,model,optimizer,batch,args,details,error)
                raise
            total+=loss*count;seen+=count
            if index%20==0 or index+1==len(loader):
                print(directory.name,f'epoch={epoch+1} batch={index+1}/{len(loader)} loss={loss:.5f}',flush=True)
        if seen!=len(loader.dataset):raise RuntimeError('Incomplete training epoch')
        scheduler.step();metrics=evaluate(model,validation,args);score=metrics['NDCG@20']
        if score>best:
            best=score;bad=0
            best_saved=dict(model_state_dict=cpu_model_state(model),args=dict(vars(args)),
                epoch=epoch+1,validation=metrics,signature=signature)
            atomic_save(directory/'best.pt',best_saved)
        else:bad+=1
        history.append(dict(epoch=epoch+1,loss=total/seen,validation=metrics,train_examples=seen,
                            seconds=time.monotonic()-started,lr=optimizer.param_groups[0]['lr']))
        atomic_save(latest,dict(model_state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            rng=rng_state(),history=history,best_score=best,bad_epochs=bad,next_epoch=epoch+1,
            signature=signature,initial_shared_hash=initial_hash,args=vars(args),best_checkpoint=best_saved))
        atomic_json(directory/'history.json',history);completed_now+=1
        print('VALIDATION',directory.name,json.dumps(history[-1]),flush=True)
    completed=len(history)>=args.epochs or (len(history)>=args.min_epochs and bad>=args.patience)
    best_saved=load_checkpoint(directory/'best.pt')
    result=dict(mode='baseline',
        seed=args.random_seed,completed=completed,epochs_completed=len(history),
        best_epoch=best_saved['epoch'],validation=best_saved['validation'],initial_shared_hash=initial_hash,
        best_checkpoint=str(directory/'best.pt'),best_sha256=digest(directory/'best.pt'),signature=signature)
    atomic_json(directory/'training_result.json',result)
    atomic_json(directory/'status.json',dict(state='completed' if completed else 'stopped_at_epoch_boundary',epochs=len(history)))
    return result


def aggregate(results,key):
    output={}
    for mode in sorted({row['mode'] for row in results}):
        rows=[row for row in results if row['mode']==mode]
        output[mode]={metric:dict(mean=statistics.mean(row[key][metric] for row in rows),
            std=statistics.stdev(row[key][metric] for row in rows) if len(rows)>1 else None,n=len(rows))
            for metric in rows[0][key]}
    return output




def cuda_runtime_settings():
    settings={name:os.environ.get(name) for name in
            ('CUDA_LAUNCH_BLOCKING','DISABLE_ADDMM_CUDA_LT','CUBLAS_WORKSPACE_CONFIG',
             'CUDA_CACHE_DISABLE','CUDA_MODULE_LOADING')}
    # PyTorch fills in LAZY during its first CUDA initialization. Record that
    # effective default from the start so repeat runs retain the same signature.
    settings['CUDA_MODULE_LOADING']=settings['CUDA_MODULE_LOADING'] or 'LAZY'
    return settings


def environment():
    result=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda_runtime=torch.version.cuda,
        numpy=np.__version__,scipy=importlib.metadata.version('scipy'),precision='float32; no AMP; TF32 disabled',
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cuda_launch_blocking=os.environ.get('CUDA_LAUNCH_BLOCKING'),cuda_runtime_settings=cuda_runtime_settings())
    if torch.cuda.is_available():
        result.update(gpu=torch.cuda.get_device_name(0),gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                      gpu_capability=list(torch.cuda.get_device_capability(0)))
    return result




def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/server_paper128.json')
    parser.add_argument('--dataset',choices=['ml-100k','amazon_beauty','steam','yelp'],default='ml-100k')
    parser.add_argument('--data_dir',type=Path,default=ROOT/'datasets/data')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=['baseline'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[1997])
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--optimizer_backend',choices=['torch','cpu'],default='torch')
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--min_epochs',type=int)
    parser.add_argument('--patience',type=int)
    parser.add_argument('--batch_size',type=int)
    parser.add_argument('--stop_after_epochs',type=int,help='Stop each arm at a complete epoch boundary; rerun to resume')
    parser.add_argument('--evaluate_test',action='store_true')
    cli=parser.parse_args()
    config=json.loads(cli.config.read_text(encoding='utf-8'))
    for key in ('epochs','min_epochs','patience','batch_size'):
        if getattr(cli,key) is not None:config[key]=getattr(cli,key)
    validate_config(config)
    if cli.threads<1 or len(set(cli.modes))!=len(cli.modes) or len(set(cli.seeds))!=len(cli.seeds):
        raise ValueError('Positive threads and distinct modes/seeds required')
    if cli.stop_after_epochs is not None and cli.stop_after_epochs<1:raise ValueError('Invalid stop_after_epochs')
    if cli.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; install a CUDA torch wheel or explicitly use --device cpu')
    torch.set_num_threads(cli.threads);torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    source=cli.data_dir.resolve()/cli.dataset/'dataset.pkl'
    data,item_mapping=load_full_dataset(source)
    details=validate_data(data);cli.output=cli.output.resolve();cli.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(cuda_runtime_settings=cuda_runtime_settings(),config=config,dataset=cli.dataset,dataset_sha256=digest(source),dataset_details=details,
        modes=cli.modes,seeds=cli.seeds,device=cli.device,optimizer_backend=cli.optimizer_backend,threads=cli.threads,
        source_sha256={name:digest(ROOT/name) for name in SOURCE_FILES},torch=str(torch.__version__),
        precision='FP32, TF32 off, deterministic algorithms',selection='validation NDCG@20; first best wins ties',
        scope='full dataset; all prefixes; full catalog; one-step holdout; validation every complete epoch')
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    if (cli.output/'protocol.json').exists():
        previous=json.loads((cli.output/'protocol.json').read_text(encoding='utf-8'))
        if previous!=protocol:raise ValueError('Output belongs to a different experiment; use a new output directory')
    else:atomic_json(cli.output/'protocol.json',protocol)
    atomic_json(cli.output/'environment.json',dict(environment(),execution_device=cli.device,optimizer_backend=cli.optimizer_backend))
    results=[]
    try:
        for seed in cli.seeds:
            for mode in cli.modes:
                args=model_args(config,data,mode,seed,cli.device);args.dataset=cli.dataset;args.item_id_offset_from_source=item_mapping['item_id_offset_from_source']
                directory=cli.output/f'seed_{seed}'/mode
                results.append(train_one(data,args,directory,cli.optimizer_backend,signature,cli.stop_after_epochs))
            hashes={row['initial_shared_hash'] for row in results if row['seed']==seed}
            if len(hashes)!=1:raise RuntimeError('Shared backbone initialization differs within a seed')
        atomic_json(cli.output/'comparison_validation.json',dict(results=results,summary=aggregate(results,'validation'),
            metric_units='percent'))
        if not all(row['completed'] for row in results):
            print('STOPPED AT COMPLETE EPOCH BOUNDARY. Same command resumes. No test evaluated.',flush=True);return
        frozen=[{key:row[key] for key in ('mode','seed','best_epoch','best_sha256')} for row in results]
        atomic_json(cli.output/'frozen_checkpoints.json',frozen)
        if cli.evaluate_test:
            for row in results:
                directory=cli.output/f'seed_{row["seed"]}'/row['mode'];cache=directory/'test_result.json'
                if cache.exists():
                    stored=json.loads(cache.read_text(encoding='utf-8'))
                    if stored['best_sha256']!=row['best_sha256'] or stored['signature']!=signature:
                        raise ValueError('Cached test belongs to another checkpoint')
                    row['test']=stored['metrics']
                else:
                    args=model_args(config,data,row['mode'],row['seed'],cli.device);args.dataset=cli.dataset;args.item_id_offset_from_source=item_mapping['item_id_offset_from_source']
                    model=build_model(args);model.load_state_dict(load_checkpoint(directory/'best.pt')['model_state_dict'])
                    row['test']=evaluate(model,eval_loader(data,args,'test'),args)
                    atomic_json(cache,dict(signature=signature,best_sha256=row['best_sha256'],metrics=row['test']))
            atomic_json(cli.output/'comparison_test.json',dict(results=results,summary=aggregate(results,'test'),
                metric_units='percent',
                note='One run per seed, no significance claim. Compare paired seeds. Test is never used for checkpoint selection.'))
        print('COMPLETE',str(cli.output),flush=True)
    except BaseException:
        atomic_json(cli.output/'failure.json',dict(error=traceback.format_exc(),
            note='No batch replaced/skipped. Resume uses last complete epoch.'))
        raise


if __name__=='__main__':main()
