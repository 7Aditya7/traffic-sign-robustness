"""Pure helpers for P3 attention investigation. No model downloads at import."""
import numpy as np
import torch
from PIL import Image, ImageDraw

REGIONS = ('symbol', 'border', 'interior', 'background')

def rollout(attentions):
    if not attentions or any(a is None for a in attentions):
        raise ValueError('Missing attention weights; use eager attention.')
    b, h, n, m = attentions[0].shape
    assert n == m and n > 1
    eye = torch.eye(n, device=attentions[0].device, dtype=torch.float32)
    joint = eye.expand(b, n, n).clone()
    maps, cls_mass = [], []
    for a in attentions:
        a = a.float()
        assert a.shape == (b,h,n,n) and torch.isfinite(a).all() and (a >= 0).all()
        assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)), atol=1e-3)
        a = a.mean(1) + eye
        a = a / a.sum(-1, keepdim=True)
        joint = a @ joint
        p = joint[:,0,1:]
        cls_mass.append(joint[:,0,0].cpu().numpy())
        maps.append((p / p.sum(-1, keepdim=True)).cpu().numpy())
    return np.stack(maps, axis=1), np.stack(cls_mass, axis=1)

def rasterize(annotation, height, width):
    """Polygons in model-input pixel coordinates. Outer and inner required; symbol may be multiple polygons."""
    def poly_mask(polys):
        im = Image.new('L',(width,height),0)
        d = ImageDraw.Draw(im)
        for p in polys:
            if len(p)<3: raise ValueError('Polygon needs >=3 vertices')
            d.polygon([tuple(map(float,v)) for v in p],fill=1)
        return np.asarray(im,dtype=bool)
    outer = poly_mask([annotation['outer']]); inner = poly_mask([annotation['inner']]); symbol = poly_mask(annotation['symbol'])
    if not outer.any() or not inner.any() or not symbol.any(): raise ValueError('Empty polygon region')
    if (inner & ~outer).any() or (symbol & ~inner).any(): raise ValueError('Inner must be inside outer; symbol inside inner')
    return np.stack([symbol,outer & ~inner,inner & ~symbol,~outer])

def region_metrics(maps, masks, grid):
    gh,gw=grid; r,h,w=masks.shape
    assert h%gh==0 and w%gw==0 and maps.shape[-1]==gh*gw
    assert (masks.sum(0)==1).all()
    weights=masks.reshape(r,gh,h//gh,gw,w//gw).mean((2,4)).reshape(r,-1)
    area=weights.mean(1); mass=maps @ weights.T
    enrichment=np.divide(mass,area,out=np.full_like(mass,np.nan),where=area>0)
    assert np.allclose(mass.sum(-1),1,atol=1e-5)
    return area,mass,enrichment

def normalized_entropy(maps):
    return -(maps*np.log(np.maximum(maps,1e-30))).sum(-1)/np.log(maps.shape[-1])

def bootstrap_mean(values, seed=42, repeats=1000):
    v=np.asarray(values,float); v=v[np.isfinite(v)]
    if not len(v): return np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed); means=v[rng.integers(0,len(v),(repeats,len(v)))].mean(1)
    return v.mean(), *np.quantile(means,[.025,.975])

def rank_patches(scores):
    return np.argsort(-np.asarray(scores),kind='stable')

def replace_patches(x, ranking, fraction, patch_size, baseline):
    """x/baseline: C,H,W normalized model inputs; row-major ranking."""
    ph,pw=patch_size; _,h,w=x.shape; gh,gw=h//ph,w//pw
    assert h%ph==0 and w%pw==0 and x.shape==baseline.shape
    assert sorted(map(int,ranking))==list(range(gh*gw))
    out=x.clone()
    for idx in ranking[:round(fraction*gh*gw)]:
        r,c=divmod(int(idx),gw); out[:,r*ph:(r+1)*ph,c*pw:(c+1)*pw]=baseline[:,r*ph:(r+1)*ph,c*pw:(c+1)*pw]
    return out

def margin(logits,target):
    other=logits.clone(); other[...,target]=-torch.inf
    return logits[...,target]-other.max(-1).values
