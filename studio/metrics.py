import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

def evaluate(pred, ref, spacing=(1.,1.), tolerance=2.):
    p,r=np.asarray(pred,bool),np.asarray(ref,bool)
    if p.shape!=r.shape or p.ndim!=2: raise ValueError('Aligned 2D masks required')
    tp=np.count_nonzero(p&r); fp=np.count_nonzero(p&~r); fn=np.count_nonzero(~p&r); tn=np.count_nonzero(~p&~r)
    ratio=lambda a,b: float(a/b) if b else float('nan')
    out=dict(dice=ratio(2*tp,2*tp+fp+fn),iou=ratio(tp,tp+fp+fn),sensitivity=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp))
    if not p.any() and not r.any(): out.update(dice=1.,iou=1.,hd95=0.,assd=0.,surface_dice=1.,empty='both')
    elif not p.any() or not r.any(): out.update(hd95=float('nan'),assd=float('nan'),surface_dice=0.,empty='one')
    else:
        a=p^ndi.binary_erosion(p); b=r^ndi.binary_erosion(r)
        d1=ndi.distance_transform_edt(~b,sampling=spacing)[a]; d2=ndi.distance_transform_edt(~a,sampling=spacing)[b]
        out.update(hd95=float(max(np.percentile(d1,95),np.percentile(d2,95))),assd=float((d1.sum()+d2.sum())/(len(d1)+len(d2))),surface_dice=float(((d1<=tolerance).sum()+(d2<=tolerance).sum())/(len(d1)+len(d2))),empty='neither')
    return out

def paired_summary(df, a,b, metric='dice', seed=42, n_boot=2000):
    # Average repeats within patient before inference; patient ID must identify independent units.
    x=df.groupby(['patient_id','model'])[metric].mean().unstack()
    if a not in x or b not in x: raise ValueError('Both model names required')
    x=x[[a,b]].dropna(); d=(x[a]-x[b]).to_numpy()
    if not len(d): raise ValueError('No paired patients')
    rng=np.random.default_rng(seed); boot=np.array([rng.choice(d,len(d),replace=True).mean() for _ in range(n_boot)])
    return dict(n_patients=len(d),mean_difference=float(d.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),p_value=float(wilcoxon(d).pvalue) if np.any(d) else 1.)
