import shutil
import pandas as pd
from config import C_VALUES, RESULT
from utils import load_data, folders, cv, save_cv, final_fit

def main():
    X,y,Xt,yt,folds=load_data()
    root=folders('exp2_regularization')
    prev=RESULT/'exp1_standardization'
    old=pd.read_csv(prev/'tables/cv_folds.csv')
    rows=old[old.model=='scaled_none'].to_dict('records')
    for penalty in ['l1','l2']:
        for C in C_VALUES:
            print(f'{penalty}: C={C:g}',flush=True)
            rows.extend(cv(X,y,folds,penalty,True,penalty,C))
    summary=save_cv(root,rows)
    tests=pd.read_csv(prev/'tables/test_summary.csv').query("model == 'scaled_none'").to_dict('records')
    for file in ['scaled_none_predictions.csv','scaled_none_weights.csv']:
        shutil.copy2(prev/'tables'/file,root/'tables'/file)
    shutil.copy2(prev/'models/scaled_none.joblib',root/'models/scaled_none.joblib')
    for penalty in ['l1','l2']:
        best=summary[summary.model==penalty].sort_values(['auc_mean','C'],ascending=[False,True]).iloc[0]
        tests.append(final_fit(root,X,y,Xt,yt,penalty,True,penalty,float(best.C)))
    pd.DataFrame(tests).to_csv(root/'tables/test_summary.csv',index=False)
    print(pd.DataFrame(tests).to_string(index=False))
if __name__=='__main__': main()
