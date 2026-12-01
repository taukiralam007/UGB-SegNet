import io,json,zipfile,hashlib,platform
from pathlib import Path
import numpy as np,pandas as pd,streamlit as st,torch
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import regionprops, label
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib.pyplot as plt
from metrics import evaluate,paired_summary
from inference import load_model,predict
st.set_page_config(page_title='UGB-SegNet Studio',layout='wide')
st.title('UGB-SegNet Studio')
st.caption('Breast ultrasound research workspace | Research use only — not for clinical decisions')
page=st.sidebar.radio('Workspace',['Image analysis','Validation','Protocol'])
if page=='Protocol':
    st.markdown('''### Validation protocol
Freeze patient-disjoint data manifests and checkpoints before testing. Report internal and independent external cohorts separately. Check dataset provenance, duplicates and pretraining overlap. Compare against matched training budgets; document deviations. Report patient-level paired uncertainty intervals and Holm-adjusted p-values for multiple comparisons. Attention entropy is a proxy, not calibrated predictive uncertainty. Clinical reader studies require appropriate approvals. Do not upload identifiable patient images.''')
    st.stop()
if page=='Validation':
    st.header('Paired model comparison')
    st.caption('Upload actual per-case results with patient_id, case_id, model, dice; repeated folds are averaged within patient.')
    f=st.file_uploader('Results CSV',type=['csv'])
    if f:
        df=pd.read_csv(f); required={'patient_id','case_id','model','dice'}
        if not required.issubset(df.columns): st.error('Required columns: '+', '.join(sorted(required)));st.stop()
        if df[list(required)].isna().any().any() or not df.dice.between(0,1).all(): st.error('Missing IDs or invalid Dice values');st.stop()
        st.dataframe(df.groupby('model').dice.agg(['mean','std','count']))
        models=sorted(df.model.unique()); a=st.selectbox('Model A',models); b=st.selectbox('Model B',models,index=min(1,len(models)-1))
        if a!=b:
            try: st.json(paired_summary(df,a,b))
            except ValueError as e: st.error(str(e))
        st.caption('Single comparison only. For a family of comparisons, adjust p-values before drawing conclusions.')
    st.stop()
repo=st.sidebar.text_input('UGB-SegNet repository path','.')
ck=st.sidebar.file_uploader('Trusted model checkpoint',type=['pth','pt'])
threshold=st.sidebar.slider('Mask threshold',.05,.95,.5,.05)
opacity=st.sidebar.slider('Overlay opacity',0.,1.,.4,.05)
f=st.file_uploader('De-identified ultrasound image',type=['png','jpg','jpeg'])
g=st.file_uploader('Reference mask (optional)',type=['png','jpg','jpeg'])
if not f or not ck:
    st.info('Select an image and a trusted, compatible checkpoint to run real inference. No synthetic results are displayed.');st.stop()
@st.cache_resource
def cached_model(data,repo,device): return load_model(data,repo,device)
try:
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model,digest=cached_model(ck.getvalue(),repo,device)
    image=Image.open(f).convert('RGB'); out=predict(model,image,device)
except Exception as e: st.error(f'Inference failed: {e}');st.stop()
p=out['probability']>threshold; original=np.array(image.resize((224,224),Image.Resampling.BICUBIC)); rgb=original.copy(); rgb[p]=((1-opacity)*rgb[p]+opacity*np.array([0,220,160])).astype('uint8')
reference=None
if g:
    refim=Image.open(g).convert('L')
    if refim.size!=image.size: st.error('Reference and image must have matching original dimensions.');st.stop()
    reference=np.array(refim.resize((224,224),Image.Resampling.NEAREST))>127
st.caption(f'Checkpoint SHA-256: {digest} | Device: {device} | Inference grid: 224 × 224')
tabs=st.tabs(['Segmentation','Uncertainty','Explainability','Morphology','Export'])
with tabs[0]:
    cols=st.columns(4); cols[0].image(original,caption='Original');cols[1].image(p.astype('uint8')*255,caption='Prediction');cols[2].image(rgb,caption='Overlay');
    if reference is not None: cols[3].image(reference.astype('uint8')*255,caption='Reference')
    if reference is not None: st.json(evaluate(p,reference))
    else: st.info('Reference mask required for accuracy metrics.')
with tabs[1]:
    u=out['uncertainty'];fig,ax=plt.subplots();im=ax.imshow(u,cmap='magma',vmin=0,vmax=1.001);fig.colorbar(im,ax=ax);ax.axis('off');st.pyplot(fig);plt.close(fig)
    st.caption('Attention-derived entropy proxy; not calibrated confidence.')
    if reference is not None:
        err=(p!=reference).ravel(); scores=u.ravel()
        if np.unique(err).size==2: st.json({'pixel_error_auroc':roc_auc_score(err,scores),'pixel_error_auprc':average_precision_score(err,scores)})
        order=np.argsort(scores); coverage=np.linspace(.1,1,10);st.line_chart(pd.DataFrame({'coverage':coverage,'pixel_error_rate':[err[order[:max(1,int(len(err)*c))]].mean() for c in coverage]}).set_index('coverage'))
        st.caption('Within-image descriptive analysis; not an independent patient-level failure-detection estimate.')
with tabs[2]:
    cols=st.columns(3)
    for col,k in zip(cols,['attn3','attn4','attn5']):
        col.image(out[k],caption=k,clamp=True)
    with torch.no_grad():
        w=torch.relu(torch.cat([model.fpn.w3,model.fpn.w4,model.fpn.w5]))+model.fpn.eps;st.bar_chart(pd.DataFrame({'weight':(w/w.sum()).cpu().numpy()},index=['fine','intermediate','coarse']))
    st.caption('Attention and fusion weights are descriptive, not causal explanations.')
with tabs[3]:
    regions=regionprops(label(p));st.dataframe(pd.DataFrame([{'component':r.label,'area_grid_px2':r.area,'major_axis_grid_px':r.major_axis_length,'minor_axis_grid_px':r.minor_axis_length,'perimeter_grid_px':r.perimeter,'eccentricity':r.eccentricity} for r in regions]));st.caption('Measurements in resized image grid only, not physical dimensions or diagnostic features.')
with tabs[4]:
    meta={'checkpoint_sha256':digest,'input_sha256':hashlib.sha256(f.getvalue()).hexdigest(),'threshold':threshold,'grid':[224,224],'torch':torch.__version__,'python':platform.python_version(),'device':device,'metrics':evaluate(p,reference) if reference is not None else None}
    def clean(x):
        if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x,float) and not np.isfinite(x): return None
        return x
    z=io.BytesIO()
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json',json.dumps(clean(meta),indent=2,allow_nan=False))
        for k,v in [('mask',p.astype('uint8')*255),('overlay',rgb)]:
            buf=io.BytesIO();Image.fromarray(v).save(buf,format='PNG');archive.writestr(k+'.png',buf.getvalue())
        for k,v in out.items():
            buf=io.BytesIO();np.save(buf,v);archive.writestr(k+'.npy',buf.getvalue())
        fig,axes=plt.subplots(1,4,figsize=(12,3));
        for ax,img,title,cmap in zip(axes,[original,p,rgb,out['uncertainty']],['Original','Prediction','Overlay','Attention entropy'],[None,'gray',None,'magma']): ax.imshow(img,cmap=cmap);ax.set_title(title);ax.axis('off')
        for fmt in ['pdf','svg','tiff']:
            buf=io.BytesIO();fig.savefig(buf,format=fmt,dpi=300,bbox_inches='tight');archive.writestr('figure.'+fmt,buf.getvalue())
        plt.close(fig)
    st.download_button('Export research bundle',z.getvalue(),'ugb_case.zip','application/zip')
