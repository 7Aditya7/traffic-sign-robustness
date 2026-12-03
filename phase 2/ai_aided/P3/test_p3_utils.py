import numpy as np, torch
from p3_utils import *
a=torch.ones(2,3,5,5)/5
m,c=rollout([a,a]); assert m.shape==(2,2,4); assert np.allclose(m,.25)
assert np.allclose(c[:,0],.6)
assert np.allclose(normalized_entropy(m),1)
mask=rasterize({'outer':[[1,1],[6,1],[6,6],[1,6]],'inner':[[2,2],[5,2],[5,5],[2,5]],'symbol':[[[3,3],[4,3],[4,4],[3,4]]]},8,8)
area,mass,e=region_metrics(m[0],mask,(2,2)); assert np.allclose(e,1); assert np.isclose(area.sum(),1)
x=torch.ones(3,8,8); b=torch.zeros_like(x); r=rank_patches([1,4,3,2]); assert list(r)==[1,2,3,0]
assert torch.equal(replace_patches(x,r,0,(4,4),b),x)
assert replace_patches(x,r,.25,(4,4),b).sum()==144
assert margin(torch.tensor([[1.,3.,2.]]),1).item()==1
assert np.allclose(bootstrap_mean([2,2,2]),[2,2,2])
print('All synthetic helper tests passed.')
