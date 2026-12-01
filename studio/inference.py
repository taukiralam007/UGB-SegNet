import hashlib, sys, pathlib, io
import numpy as np
from PIL import Image
import torch

def load_model(checkpoint, repo, device):
    sys.path.insert(0,str(pathlib.Path(repo).resolve()))
    from ugbnet_segmentation_improved import UGBSegNetImproved
    # Original class may download ImageNet weights during construction.
    model=UGBSegNetImproved().to(device)
    state=torch.load(io.BytesIO(checkpoint),map_location=device,weights_only=True)
    model.load_state_dict(state.get('model_state_dict',state),strict=True)
    return model.eval(), hashlib.sha256(checkpoint).hexdigest()

@torch.inference_mode()
def predict(model,image,device):
    arr=np.asarray(image.convert('RGB').resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)/255
    arr=(arr-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    out=model(torch.from_numpy(arr.transpose(2,0,1).copy())[None].to(device))
    return {'probability':torch.sigmoid(out['main'])[0,0].cpu().numpy(), **{k:out[k][0,0].cpu().numpy() for k in ('uncertainty','attn3','attn4','attn5')}}
