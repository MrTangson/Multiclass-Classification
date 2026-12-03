import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
from config import RESULT

def save(path):
    plt.tight_layout(); plt.savefig(path,dpi=200); plt.close()

def roc(root):
    plt.figure(figsize=(6,5))
    for name in pd.read_csv(root/'tables/test_summary.csv').model:
        d=pd.read_csv(root/'tables'/f'{name}_predictions.csv')
        fpr,tpr,_=roc_curve(d.label,d.probability)
        plt.plot(fpr,tpr,label=f'{name} (AUC={roc_auc_score(d.label,d.probability):.3f})')
    plt.plot([0,1],[0,1],'--',color='gray'); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.legend(); save(root/'figures/roc.png')

def main():
    a=RESULT/'exp1_standardization'; b=RESULT/'exp2_regularization'
    roc(a); roc(b)
    d=pd.read_csv(b/'tables/cv_summary.csv')
    plt.figure(figsize=(7,5))
    for name in ['l1','l2']:
        s=d[d.model==name].sort_values('C'); plt.errorbar(s.C,s.auc_mean,yerr=s.auc_std,marker='o',label=name)
    plt.axhline(d[d.model=='scaled_none'].auc_mean.iloc[0],linestyle='--',label='None'); plt.xscale('log'); plt.xlabel('C'); plt.ylabel('Validation ROC-AUC (mean ± SD)'); plt.legend(); save(b/'figures/c_search.png')
    plt.figure(figsize=(10,9)); names=['scaled_none','l1','l2']; pos=np.arange(30)
    for i,name in enumerate(names):
        w=pd.read_csv(b/'tables'/f'{name}_weights.csv'); plt.barh(pos+(i-1)*.25,w.weight,height=.25,label=name)
    plt.yticks(pos,w.feature); plt.xlabel('Coefficient (standardized features)'); plt.legend(); save(b/'figures/weights.png')
    out=RESULT/'summary'; (out/'tables').mkdir(parents=True,exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    tests=pd.concat([pd.read_csv(a/'tables/test_summary.csv'),pd.read_csv(b/'tables/test_summary.csv')]).drop_duplicates('model')
    tests.to_csv(out/'tables/all_test_models.csv',index=False)
    plt.figure(figsize=(9,5)); tests.set_index('model')[['accuracy','precision','recall','f1','bac','auc']].plot.bar(ax=plt.gca()); plt.ylim(0,1.05); plt.ylabel('Score'); plt.xticks(rotation=0); save(out/'figures/test_metrics.png')
    print(tests.to_string(index=False))
if __name__=='__main__': main()
