from pathlib import Path
import json
"""Small 2-D U-Net with fixed-order frame stacking for causal temporal input."""
import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())

class UNet(nn.Module):
    def __init__(self,frames=10):
        super().__init__();self.frames=frames
        channels=[8,16,24,32];self.enc=nn.ModuleList();c=frames
        for n in channels:self.enc.append(Block(c,n));c=n
        self.mid=Block(32,48);self.dec=nn.ModuleList();c=48
        for n in reversed(channels):self.dec.append(Block(c+n,n));c=n
        self.out=nn.Conv2d(8,2,1)
        self.view_head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(48,2))
    def forward(self,x):
        skips=[]
        for block in self.enc:x=block(x);skips.append(x);x=F.max_pool2d(x,2)
        x=self.mid(x)
        view_logits=self.view_head(x)
        for block,skip in zip(self.dec,reversed(skips)):
            x=block(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='nearest'),skip],1))
        return self.out(x),view_logits

def auto_forward(model,windows):
    maps,views=model(windows)
    chosen=views.argmax(1)
    return maps[torch.arange(len(chosen),device=maps.device),chosen],views

def locations(logits):
    """Peak's 3x3 neighbourhood centroid, in network pixel-corner coordinates."""
    b,h,w=logits.shape;peak=logits.flatten(1).argmax(1);py=peak//w;px=peak%w
    yy,xx=torch.meshgrid(torch.arange(h,device=logits.device),torch.arange(w,device=logits.device),indexing='ij')
    mask=(xx[None]-px[:,None,None]).abs()<=1
    mask &= (yy[None]-py[:,None,None]).abs()<=1
    p=logits.masked_fill(~mask,-1e9).flatten(1).softmax(1).reshape(b,h,w)
    return torch.stack([(p*(xx+.5)).sum((1,2)),(p*(yy+.5)).sum((1,2))],1)

def confidence(logits,xy,temperature,mm_per_net_pixel,tolerance=1.):
    """Model spatial probability mass within tolerance of prediction; not a guarantee."""
    b,h,w=logits.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=logits.device)+.5,torch.arange(w,device=logits.device)+.5,indexing='ij')
    mask=((xx[None]-xy[:,0,None,None])*mm_per_net_pixel[0])**2+((yy[None]-xy[:,1,None,None])*mm_per_net_pixel[1])**2<=tolerance**2
    p=(logits/temperature).flatten(1).softmax(1).reshape(b,h,w)
    return (p*mask).sum((1,2))
root=Path(__file__).resolve().parents[2]/"04_unet_model"
ck=torch.load(root/"model.pt",map_location="cpu",weights_only=True)
net=UNet(10);net.load_state_dict(ck['state_dict']);net.eval()
torch.onnx.export(net,torch.zeros(1,10,192,256),root/'model.onnx',opset_version=17,input_names=['frames'],output_names=['maps','views'],dynamo=False)
print(ck['epoch'],ck['temperature'])
(root/'settings.json').write_text(json.dumps({'temperature':ck['temperature'],'epoch':ck['epoch']}))
