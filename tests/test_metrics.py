import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'studio'))
import numpy as np
import pandas as pd
from metrics import evaluate, paired_summary

def test_identical():
    a=np.zeros((12,12),bool);a[2:5,2:5]=True
    m=evaluate(a,a);assert m['dice']==1 and m['hd95']==0 and m['surface_dice']==1

def test_empty():
    a=np.zeros((12,12),bool);b=a.copy();b[2:5,2:5]=True
    assert np.isnan(evaluate(a,b)['hd95']);assert evaluate(a,b)['dice']==0

def test_shift():
    a=np.zeros((12,12),bool);a[2:5,2:5]=True;b=np.roll(a,1,axis=0)
    assert evaluate(a,b)['hd95']==1

def test_patient_pairs():
    df=pd.DataFrame({'patient_id':['a','a','a','b','b'],'model':['x','x','y','x','y'],'dice':[.8,.8,.6,.9,.7]})
    r=paired_summary(df,'x','y',n_boot=100);assert r['n_patients']==2 and abs(r['mean_difference']-.2)<1e-8
