"""One recording, fixed temporal split and direct multi-output regression."""
import copy
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
import pandas as pd
from protocol import ROOT, GROUPS, segments, scores

OUT=ROOT/'results'; MODELS=ROOT/'models'
SEEDS=(11,23,47)
torch.set_num_threads(1)

def net():
    return nn.ModuleList([nn.GRU(14,32,batch_first=True),nn.Linear(32,3)])

def predict(model,x):
    return model[1](model[0](x)[1][0])

def fit(task):
    key,seed=task
    return fit_gru(key, seed, z['train'], parts['train'][1], z['val'],
                   parts['val'][1], MODELS / f'{key}_{seed}.pt')


def fit_gru(key, seed, train_x, train_y, val_x, val_y, checkpoint):
    return fit_direct(key, seed, train_x, train_y, val_x, val_y, checkpoint, net, predict)

def fit_direct(key, seed, train_x, train_y, val_x, val_y, checkpoint, model_factory, forecast):
    """Shared optimizer, update budget and validation selection for direct predictors."""
    torch.manual_seed(seed)
    model=model_factory()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    mask=torch.zeros(14);mask[GROUPS[key]]=1
    x=torch.from_numpy(train_x)*mask
    y=torch.from_numpy(train_y)
    v=torch.from_numpy(val_x)*mask
    vy=torch.from_numpy(val_y)
    best=np.inf;log=[]
    for epoch in range(1,21):
        for i in torch.randperm(len(y)).split(256):
            loss=(forecast(model,x[i])-y[i]).square().mean()
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        with torch.no_grad():
            error=float((forecast(model,v)-vy).square().mean().sqrt())
        log.append((key,seed,epoch,error))
        if error<best:
            best=error;weights=copy.deepcopy(model.state_dict());best_epoch=epoch
    torch.save(dict(weights=weights,mask=mask,epoch=best_epoch),checkpoint)
    return log

def ridge(key):
    cols=GROUPS[key]
    def design(k):
        x=z[k][:,:,cols].astype('d').reshape(len(z[k]),-1)
        return np.c_[x,np.ones(len(x))]
    x=design('train');v=design('val')
    gram=x.T@x;rhs=x.T@parts['train'][1]
    reg=np.eye(len(gram));reg[-1,-1]=0
    opts=[]
    for alpha in [1.,10.,100.,1000.,10000.,100000.]:
        coef=np.linalg.solve(gram+reg*alpha,rhs)
        opts.append((np.mean((v@coef-parts['val'][1])**2),alpha,coef))
    mse,alpha,coef=min(opts,key=lambda v:v[0])
    np.savez(MODELS/f'{key}_ridge.npz',coef=coef,alpha=alpha,cols=cols)
    return key,alpha,np.sqrt(mse)

def run():
    global parts,z
    OUT.mkdir(exist_ok=True);MODELS.mkdir(exist_ok=True)
    parts=segments()
    train=parts['train'][0].astype('d')
    mu=train.mean((0,1));sd=train.std((0,1)).clip(1e-6)
    np.savez(MODELS/'scale.npz',mu=mu,sd=sd)
    z={k:((v[0]-mu)/sd).astype('f') for k,v in parts.items()}
    with ProcessPoolExecutor(max_workers=6) as pool:
        logs=list(pool.map(fit,[(k,s) for s in SEEDS for k in GROUPS]))
    pd.DataFrame(sum(logs,[]),columns=['input','seed','epoch','val_rmse']).to_csv(OUT/'epochs.csv',index=False)
    pd.DataFrame([ridge(k) for k in GROUPS],columns=['input','alpha','val_rmse']).to_csv(OUT/'ridge.csv',index=False)
    evaluate(parts,z)

def evaluate(parts,z):
    x,y,t,m=parts['test']
    preds={'hold':x[:,-1,:3]}
    # Least squares line fitted to five recent readings, extrapolated 10 steps.
    a=np.arange(-4,1)
    preds['linear']=np.einsum('i,nij->nj',np.array([10.,1.])@np.linalg.pinv(np.c_[a,np.ones(5)]),x[:,-5:,:3])
    for k in GROUPS:
        p=np.load(MODELS/f'{k}_ridge.npz')
        xx=z['test'][:,:,p['cols']].reshape(len(t),-1)
        preds['ridge_'+k]=np.c_[xx,np.ones(len(t))]@p['coef']
        for seed in SEEDS:
            model=net()
            state=torch.load(MODELS/f'{k}_{seed}.pt',weights_only=True)
            model.load_state_dict(state['weights']);model.eval()
            with torch.no_grad():
                preds[f'GRU_{k}_{seed}']=predict(model,torch.from_numpy(z['test'])*state['mask']).numpy()
    np.savez_compressed(OUT/'test_predictions.npz',t=t,mode=m,target=y,**preds)
    rows=[]
    for key,p in preds.items():
        assert np.isfinite(p).all()
        for label,mask in [('all',t>=0),('stair',m=='stair'),('walk',m=='walk'),('switch',m=='switch'),('before190',t<190),('after190',t>=190)]:
            alg,features,seed=(key.split('_')+['-','-'])[:3]
            rows.append(dict(model=alg,inputs=features,seed=seed,segment=label,**scores(p[mask]-y[mask])))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'metrics.csv',index=False)
    agg=df.groupby(['model','inputs','segment']).agg(n=('n','first'),rmse=('rmse','mean'),seed_sd=('rmse','std'),mae=('mae','mean'),p95_abs=('p95_abs','mean')).reset_index()
    agg.to_csv(OUT/'summary.csv',index=False)
    print(agg.pivot(index=['model','inputs'],columns='segment',values='rmse').round(4).to_string())

if __name__=='__main__':run()
