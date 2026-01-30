import torch
import timm
import os
opj = os.path.join
class TimmCNNEncoder(torch.nn.Module):
    def __init__(self, model_name: str = 'resnet50.tv_in1k', 
                 kwargs: dict = {'features_only': True, 'out_indices': (3,), 'pretrained': False, 'num_classes': 0}, 
                 pool: bool = True):
        super().__init__()
        # assert kwargs.get('pretrained', False), 'only pretrained models are supported'
        self.model = timm.create_model(model_name,**kwargs)
        curdir = os.path.dirname(os.path.abspath(__file__))
        state_dict = torch.load(opj(curdir,'resnet50tv_in1k.bin'), map_location='cpu')
        self.model.load_state_dict(state_dict, strict=False)
        self.model_name = model_name
        if pool:
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
        else:
            self.pool = None
    
    def forward(self, x):
        out = self.model(x)
        if isinstance(out, list):
            assert len(out) == 1
            out = out[0]
        if self.pool:
            out = self.pool(out).squeeze(-1).squeeze(-1)
        return out