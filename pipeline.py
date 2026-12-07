"""Educational binary image classifier. Class 1 = visible fire."""
from pathlib import Path
import hashlib, random, json
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

SIZE=96
CLASSES=['no_fire','fire']
EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def curate(root):
    root=Path(root); rows=[]; log={'invalid':0,'duplicates':0,'conflicting_images_removed':0,'unsupported':0}
    groups={}
    manifest=root/'groups.csv'
    if manifest.exists():
        g=pd.read_csv(manifest,dtype=str)
        if not {'path','group'} <= set(g.columns) or g[['path','group']].isna().any().any() or g.path.duplicated().any(): raise ValueError('groups.csv must have unique paths and nonempty group identifiers')
        groups=dict(zip(g.path,g.group))
    for label, name in enumerate(CLASSES):
        folder=root/name
        if not folder.is_dir(): raise FileNotFoundError(f'Missing {folder}; see README')
        for p in sorted(folder.rglob('*')):
            if not p.is_file(): continue
            if p.suffix.lower() not in EXT: log['unsupported']+=1; continue
            im=cv2.imread(str(p))
            if im is None or min(im.shape[:2])<16: log['invalid']+=1; continue
            digest=hashlib.sha256(str(im.shape).encode()+im.tobytes()).hexdigest()
            rel=p.relative_to(root).as_posix()
            if groups and rel not in groups: raise ValueError(f'Missing group for {rel}')
            rows.append(dict(path=str(p),label=label,hash=digest,group=groups.get(rel,digest),width=im.shape[1],height=im.shape[0]))
    if not rows: raise ValueError('No valid images')
    df=pd.DataFrame(rows)
    conflict=df.groupby('hash').label.nunique(); bad=conflict[conflict>1].index
    log['conflicting_images_removed']=int(df.hash.isin(bad).sum()); df=df[~df.hash.isin(bad)].copy()
    if groups and (df.groupby('hash').group.nunique()>1).any(): raise ValueError('Identical images assigned to different groups; reconcile groups.csv')
    log['duplicates']=int(df.duplicated('hash').sum()); df=df.drop_duplicates('hash').reset_index(drop=True)
    log['cleaned']=len(df); log['grouped_split']=bool(groups)
    if set(df.label)!={0,1}: raise ValueError('Both classes required')
    return df,log

def split_data(df,grouped=False):
    if grouped:
        folds=[te for _,te in StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(df,df.label,df.group)]
        te=df.iloc[folds[0]]; va=df.iloc[folds[1]]; tr=df.iloc[np.concatenate(folds[2:])]
        assert not (set(tr.group)&set(te.group) or set(tr.group)&set(va.group) or set(va.group)&set(te.group))
    else:
        tr,rest=train_test_split(df,test_size=.30,random_state=42,stratify=df.label)
        va,te=train_test_split(rest,test_size=.50,random_state=42,stratify=rest.label)
    if any(set(x.label)!={0,1} for x in (tr,va,te)): raise ValueError('Each split needs both classes; add more independent examples or groups')
    return tuple(x.reset_index(drop=True) for x in (tr,va,te))

def preprocess(im,augment=False):
    if im is None or im.ndim!=3 or im.shape[2]!=3: raise ValueError('Expected BGR image')
    x=cv2.cvtColor(cv2.resize(im,(SIZE,SIZE),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    if augment:
        if random.random()<.5: x=cv2.flip(x,1)
        mat=cv2.getRotationMatrix2D((SIZE/2,SIZE/2),random.uniform(-12,12),1)
        x=cv2.warpAffine(x,mat,(SIZE,SIZE),borderMode=cv2.BORDER_REFLECT_101)
        x=np.clip(x.astype(np.float32)*random.uniform(.8,1.2)+random.uniform(-12,12),0,255)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1),dtype=np.float32))/255.

class Images(Dataset):
    def __init__(self,df,augment=False): self.df=df; self.augment=augment
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; return preprocess(cv2.imread(r.path),self.augment),torch.tensor(float(r.label))

class FireCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]; inp=3
        for n in (16,32,64):
            layers.extend([nn.Conv2d(inp,n,3,padding=1),nn.BatchNorm2d(n),nn.ReLU(),nn.MaxPool2d(2)]); inp=n
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(256,64),nn.ReLU(),nn.Dropout(.25),nn.Linear(64,1))
    def forward(self,x): return self.head(self.features(x)).squeeze(1)

@torch.inference_mode()
def evaluate(model,loader,device,criterion):
    model.eval(); ys=[]; ps=[]; loss=0
    for x,y in loader:
        x,y=x.to(device),y.to(device); z=model(x); loss+=criterion(z,y).item()*len(y)
        ys.extend(y.cpu().numpy()); ps.extend(z.sigmoid().cpu().numpy())
    return np.asarray(ys,dtype=int),np.asarray(ps),loss/len(ys)

def metric_dict(y,p,threshold):
    pred=(p>=threshold).astype(int)
    return dict(accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),roc_auc=float(roc_auc_score(y,p)),threshold=float(threshold))

def train(root,out,epochs=12,batch_size=32,demo=False):
    if epochs<1 or batch_size<1: raise ValueError('Positive epochs and batch size required')
    seed_all(); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df,log=curate(root); tr,va,te=split_data(df,log['grouped_split']); log.update(train=len(tr),validation=len(va),test=len(te),synthetic_demo=demo)
    (out/'cleaning_log.json').write_text(json.dumps(log,indent=2))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=FireCNN().to(device)
    loaders=[DataLoader(Images(x,i==0),batch_size=batch_size,shuffle=i==0,num_workers=0) for i,x in enumerate((tr,va,te))]
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(tr.label==0).sum()/(tr.label==1).sum()],dtype=torch.float32,device=device))
    opt=torch.optim.Adam(model.parameters(),lr=.001); hist=[]; best=float('inf'); state=None; stale=0
    for ep in range(1,epochs+1):
        model.train(); total=0; correct=0
        for x,y in loaders[0]:
            x,y=x.to(device),y.to(device); opt.zero_grad(); z=model(x); loss=criterion(z,y); loss.backward(); opt.step(); total+=loss.item()*len(y); correct+=int(((z>=0)==(y>=.5)).sum())
        vy,vp,vl=evaluate(model,loaders[1],device,criterion)
        hist.append(dict(epoch=ep,train_loss=total/len(tr),validation_loss=vl,train_accuracy=correct/len(tr),validation_accuracy=accuracy_score(vy,vp>=.5)))
        print(f'Epoch {ep}: validation loss {vl:.4f}',flush=True)
        if vl<best: best=vl; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=4: break
    model.load_state_dict(state); vy,vp,_=evaluate(model,loaders[1],device,criterion)
    # Choose threshold on validation only, targeting F1; test data not used for tuning.
    threshold=float(max(np.linspace(.1,.9,33),key=lambda t:(f1_score(vy,vp>=t,zero_division=0),-abs(t-.5))))
    y,p,_=evaluate(model,loaders[2],device,criterion); pred=(p>=threshold).astype(int)
    metrics=metric_dict(y,p,threshold); metrics.update(synthetic_demo=demo,device=str(device),epochs_completed=len(hist))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); report=pd.DataFrame(classification_report(y,pred,labels=[0,1],target_names=CLASSES,zero_division=0,output_dict=True)).T
    report.to_csv(out/'classification_report.csv'); pd.DataFrame(hist).to_csv(out/'training_history.csv',index=False)
    pd.DataFrame({'path':te.path,'actual':y,'predicted':pred,'fire_score':p}).to_csv(out/'test_predictions.csv',index=False)
    torch.save({'state_dict':state,'threshold':threshold,'size':SIZE,'synthetic_demo':demo},out/'forest_fire_cnn.pt')
    charts(out,df,tr,va,te,hist,y,p,pred,report,demo)
    cm=confusion_matrix(y,pred,labels=[0,1]); (out/'insights.txt').write_text(f'Data: {"synthetic colored shapes; software test only" if demo else "user-provided image dataset"}\nTest F1: {metrics["f1"]:.3f}; fire recall: {metrics["recall"]:.3f}; ROC-AUC: {metrics["roc_auc"]:.3f}.\nFalse negatives: {cm[1,0]}; false positives: {cm[0,1]}.\nValidation-selected threshold: {threshold:.3f}.\nNo operational safety claim; evaluate independent events, smoke, fog, sunsets, night and camera conditions.\n')
    return metrics

def charts(out,df,tr,va,te,hist,y,p,pred,report,demo):
    suffix=' — synthetic test' if demo else ''
    def save(name): plt.tight_layout(); plt.savefig(out/name,dpi=130); plt.close()
    plt.figure(figsize=(6,4)); df.label.value_counts().sort_index().rename(index=dict(enumerate(CLASSES))).plot.bar(rot=0); plt.ylabel('Images'); plt.title('Class distribution'+suffix); save('01_class_distribution.png')
    plt.figure(figsize=(6,4)); pd.DataFrame({n:x.label.value_counts().reindex([0,1],fill_value=0).values for n,x in [('Train',tr),('Validation',va),('Test',te)]},index=CLASSES).T.plot.bar(rot=0); plt.ylabel('Images'); plt.title('Dataset splits'+suffix); save('02_dataset_splits.png')
    h=pd.DataFrame(hist); fig,ax=plt.subplots(1,2,figsize=(10,4));
    for a,col in zip(ax,['loss','accuracy']):
        a.plot(h.epoch,h['train_'+col],label='Train'); a.plot(h.epoch,h['validation_'+col],label='Validation'); a.set(xlabel='Epoch',ylabel=col); a.legend()
    fig.suptitle('Training history'+suffix); save('03_training_curves.png')
    plt.figure(figsize=(5,4)); sns.heatmap(confusion_matrix(y,pred,labels=[0,1]),annot=True,fmt='d',xticklabels=CLASSES,yticklabels=CLASSES,cmap='Blues'); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('Confusion matrix'+suffix); save('04_confusion_matrix.png')
    plt.figure(); report.loc[CLASSES,['precision','recall','f1-score']].plot.bar(rot=0); plt.ylim(0,1.08); plt.title('Classification metrics'+suffix); save('05_class_metrics.png')
    fpr,tpr,_=roc_curve(y,p); plt.figure(figsize=(6,4)); plt.plot(fpr,tpr,label=f'AUC={roc_auc_score(y,p):.3f}'); plt.plot([0,1],[0,1],'--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend(); plt.title('ROC curve'+suffix); save('06_roc_curve.png')
    fig,axes=plt.subplots(2,4,figsize=(10,5));
    for a,i in zip(axes.flat,range(min(8,len(te)))):
        a.imshow(cv2.cvtColor(cv2.imread(te.iloc[i].path),cv2.COLOR_BGR2RGB)); a.set_title(f'{CLASSES[y[i]]} → {CLASSES[pred[i]]}',fontsize=9); a.axis('off')
    fig.suptitle('Held-out examples'+suffix); save('07_prediction_examples.png')
    plt.close('all')
