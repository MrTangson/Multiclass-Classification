import pandas as pd
from utils import load_data, folders, cv, save_cv, final_fit

def main():
    X,y,Xt,yt,folds=load_data()
    root=folders('exp1_standardization')
    rows=[]; tests=[]
    for name,scale in [('raw_none',False),('scaled_none',True)]:
        rows.extend(cv(X,y,folds,name,scale,None,None))
        tests.append(final_fit(root,X,y,Xt,yt,name,scale,None,None))
    save_cv(root,rows)
    pd.DataFrame(tests).to_csv(root/'tables/test_summary.csv',index=False)
    print(pd.DataFrame(tests).to_string(index=False))
if __name__=='__main__': main()
