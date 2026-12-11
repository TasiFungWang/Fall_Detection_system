import torch
from torch import nn
from ms6_features import LENGTHS
from joint9_data import RGB_DIM,MOTION_DIM
KINDS={'A':('pose',),'B':('pose',),'C':('rgb',),'D':('pose','motion'),'E':('pose','rgb'),'F':('pose','rgb','motion')}
class JointNet(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.branches=KINDS[kind]
        if 'pose' in self.branches:
            self.pose_proj=nn.Sequential(nn.Linear(68,48),nn.LayerNorm(48),nn.ReLU(),nn.Dropout(.2))
            self.pose_gru=nn.GRU(48,32,batch_first=True,bidirectional=True);self.pose_attn=nn.Linear(64,1)
        if 'rgb' in self.branches:
            self.rgb_proj=nn.Sequential(nn.Linear(RGB_DIM,48),nn.LayerNorm(48),nn.ReLU(),nn.Dropout(.4))
            self.rgb_gru=nn.GRU(49,32,batch_first=True,bidirectional=True)
        if 'motion' in self.branches:
            self.motion_gru=nn.GRU(MOTION_DIM+1,32,batch_first=True,bidirectional=True)
        self.gates=nn.ModuleList([nn.Linear(64,1) for _ in self.branches])
        self.head=nn.Sequential(nn.Linear(64*len(self.branches)+len(self.branches),32),nn.LayerNorm(32),nn.ReLU(),nn.Dropout(.35),nn.Linear(32,1))
    def forward(self,x,m,r,g,q):
        z=[];valid=[]
        if 'pose' in self.branches:
            a=[];off=0
            for n in LENGTHS:
                _,h=self.pose_gru(self.pose_proj(x[:,off:off+n]));a.append(torch.cat([h[-2],h[-1]],1));off+=n
            a=torch.stack(a,1);w=self.pose_attn(a).squeeze(-1).masked_fill(~m,-1e4).softmax(1)
            z.append((a*w[:,:,None]).sum(1));valid.append(m.any(1))
        if 'rgb' in self.branches:
            rr=self.rgb_proj(r)*q[:,:,None]
            _,h=self.rgb_gru(torch.cat([rr,q[:,:,None].float()],2));z.append(torch.cat([h[-2],h[-1]],1));valid.append(q[:,-1])
        if 'motion' in self.branches:
            _,h=self.motion_gru(torch.cat([g*q[:,:,None],q[:,:,None].float()],2));z.append(torch.cat([h[-2],h[-1]],1));valid.append(q[:,-1])
        valid=torch.stack(valid,1)
        if self.training and len(z)>1:
            drop=valid & (torch.rand_like(valid.float())>.15)
            valid=torch.where(drop.any(1,keepdim=True),drop,valid)
        w=torch.cat([gate(a) for gate,a in zip(self.gates,z)],1).masked_fill(~valid,-1e4).softmax(1)*valid
        h=torch.cat([a*w[:,i,None] for i,a in enumerate(z)]+[valid.float()],1)
        return self.head(h).squeeze(1)
