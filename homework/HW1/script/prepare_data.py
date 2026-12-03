import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
from config import DATA, SEED

def main():
    for folder in ['raw', 'processed']:
        (DATA / folder).mkdir(parents=True, exist_ok=True)
    d = load_breast_cancer(as_frame=True)
    df = d.data.copy()
    df['label'] = 1 - d.target
    df.to_csv(DATA / 'raw/breast_cancer.csv', index=False)
    train, test = train_test_split(df, test_size=.2, stratify=df.label, random_state=SEED)
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    train.to_csv(DATA / 'processed/train_val.csv', index=False)
    test.to_csv(DATA / 'processed/test.csv', index=False)
    splits = {}
    for i, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, train.label)):
        splits[f'train_{i}'], splits[f'val_{i}'] = tr, va
    np.savez(DATA / 'processed/cv_splits.npz', **splits)
    summary = pd.DataFrame([{'split': name, 'total': len(x), 'benign': int((x.label==0).sum()), 'malignant': int((x.label==1).sum())} for name,x in [('all',df),('train_val',train),('test',test)]])
    summary.to_csv(DATA / 'processed/dataset_summary.csv', index=False)
    print(summary.to_string(index=False))
if __name__ == '__main__': main()
