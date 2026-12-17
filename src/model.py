import torch,torch.nn as nn,torch.nn.functional as F
from torch.func import functional_call
class Blk(nn.Module):
    def __init__(s,i,o,st):
        super().__init__(); s.a=nn.Conv1d(i,o,7,st,3,bias=False); s.n=nn.GroupNorm(8,o); s.b=nn.Conv1d(o,o,7,1,3,bias=False); s.m=nn.GroupNorm(8,o); s.s=nn.Conv1d(i,o,1,st,bias=False)
    def forward(s,x): return F.relu(s.m(s.b(F.relu(s.n(s.a(x)))))+s.s(x))
class Net(nn.Module):
    """ECG conv encoder + demographics, linear head on GAP features, so CAM needs no second backward pass."""
    W=96
    def __init__(s,k=9):
        super().__init__(); s.f=nn.Sequential(nn.Conv1d(12,32,15,2,7),nn.GroupNorm(8,32),nn.ReLU(),Blk(32,32,2),Blk(32,64,2),Blk(64,s.W,2),Blk(s.W,s.W,1)); s.t=nn.Linear(4,16); s.h=nn.Linear(s.W+16,k)
    def forward(s,x,t,maps=False):
        f=s.f(x); z=s.h(torch.cat([f.mean(-1),F.relu(s.t(t))],1)); return (z,f) if maps else z
def cam(net_w,f,c): return torch.einsum('bk,kd,bdt->bt',c,net_w[:,:Net.W],f)
