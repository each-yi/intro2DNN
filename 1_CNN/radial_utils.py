"""Radial encoding matching the executed CNN notebook."""
import numpy as np
from PIL import Image

def radial_map(a):
    a = np.asarray(a)
    assert a.ndim == 2 and np.isin(a, [0,1,2]).all() and np.any(a)
    ys, xs = np.nonzero(a > 0)
    d = np.hypot(ys-ys.mean(), xs-xs.mean())
    r = np.zeros(a.shape, dtype=np.uint8)
    r[ys,xs] = np.rint(255*d/max(float(d.max()),1e-8)).astype(np.uint8)
    return r

def encode_wafer(a, size=96, resize="letterbox", radial=True):
    """Return float32 CHW; direct resize is an optional SSL adaptation, not CNN protocol."""
    a = np.asarray(a); r = radial_map(a)
    h,w = a.shape
    if resize == "letterbox":
        nw,nh=max(1,round(w*size/max(h,w))),max(1,round(h*size/max(h,w)))
    elif resize == "direct":
        nw=nh=size
    else: raise ValueError(resize)
    left,top=(size-nw)//2,(size-nh)//2
    x=np.zeros((2,size,size),dtype=np.uint8)
    for ch,v in enumerate([a.astype(np.uint8),r]):
        x[ch,top:top+nh,left:left+nw]=np.asarray(Image.fromarray(v).resize((nw,nh),Image.Resampling.NEAREST))
    x=x.astype(np.float32); x[0]/=2; x[1]/=255
    if not radial: x[1]=0
    return x
