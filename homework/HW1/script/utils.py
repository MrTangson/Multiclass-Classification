import time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
from config import DATA, RESULT, SEED

def load_data():
    a = pd.read_csv(DATA/'processed/train_val.csv')
    b = pd.read_csv(DATA/'processed/test.csv')
    with np.load(DATA/'processed/cv_splits.npz') as s:
        folds = [(s[f'train_{i}'],s[f'val_{i}']) for i in range(5)]
    return a.drop(columns='label'), a.label, b.drop(columns='label'), b.label, folds

def folders(name):
    root = RESULT/name
    for sub in ['tables','figures','models']:
        (root/sub).mkdir(parents=True, exist_ok=True)
    return root

def fit(X,y,scale,penalty,C):
    model = Pipeline([('scale',StandardScaler() if scale else 'passthrough'),('lr',LogisticRegression(solver='saga',penalty=penalty,C=1.0 if C is None else C,max_iter=10000,tol=1e-4,random_state=SEED))])
    start=time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(X,y)
    info={'fit_seconds':time.perf_counter()-start,'iterations':int(model['lr'].n_iter_[0]),'converged':not any(issubclass(v.category,ConvergenceWarning) for v in w)}
    return model,info

def metrics(y,p):
    pred=(p>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred),f1=f1_score(y,pred),bac=balanced_accuracy_score(y,pred),auc=roc_auc_score(y,p),tn=tn,fp=fp,fn=fn,tp=tp)

def cv(X,y,folds,name,scale,penalty,C):
    rows=[]
    for i,(tr,va) in enumerate(folds,1):
        m,info=fit(X.iloc[tr],y.iloc[tr],scale,penalty,C)
        rows.append(dict(model=name,C=C,fold=i,**info,**metrics(y.iloc[va],m.predict_proba(X.iloc[va])[:,1])))
    return rows

def final_fit(root,X,y,Xt,yt,name,scale,penalty,C):
    m,info=fit(X,y,scale,penalty,C)
    p=m.predict_proba(Xt)[:,1]
    joblib.dump(m,root/'models'/f'{name}.joblib')
    pd.DataFrame({'label':yt,'probability':p,'prediction':(p>=.5).astype(int)}).to_csv(root/'tables'/f'{name}_predictions.csv',index=False)
    pd.DataFrame({'feature':X.columns,'weight':m['lr'].coef_[0]}).to_csv(root/'tables'/f'{name}_weights.csv',index=False)
    return dict(model=name,C=C,**info,**metrics(yt,p))

def save_cv(root,rows):
    df=pd.DataFrame(rows)
    df.to_csv(root/'tables/cv_folds.csv',index=False)
    cols=['accuracy','precision','recall','f1','bac','auc','fit_seconds','iterations','converged']
    summary=df.groupby(['model','C'],dropna=False)[cols].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary=summary.reset_index()
    summary.to_csv(root/'tables/cv_summary.csv',index=False)
    return summary
