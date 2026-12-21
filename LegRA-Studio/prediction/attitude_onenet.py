"""OneNet-FSNet adaptation for a delayed 50 ms body-rotation label on TRON1."""
import hashlib
import sys

import numpy as np
import torch
from torch import nn


class OneNet(nn.Module):
    def __init__(self, source):
        super().__init__()
        folder = source/'OneNet-master/models'
        hashes = {
            'fsnet.py': '4a1407633c87f8dfae8ee808ed57d278d207c9359344c6afb81992e79d8d8a82',
            'fsnet_.py': '665b189213f26dca40bf9524822b83ad7d66343aff8e92740d64133d975fca1b',
        }
        for name, digest in hashes.items():
            if hashlib.sha256((folder/'ts2vec'/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Unexpected OneNet encoder source: {name}')
        sys.path.insert(0, str(folder))
        from ts2vec.fsnet import TSEncoder

        # Both encoders are from the authors. The first treats each channel's
        # history as a token, the second treats each time point as a token.
        cfg = dict(hidden_dims=16, output_dims=32, depth=2, device=torch.device('cpu'))
        self.time = TSEncoder(input_dims=20, **cfg)
        self.joint = TSEncoder(input_dims=12, **cfg)
        self.time_head = nn.Linear(32, 1)
        self.joint_head = nn.Linear(32, 3)
        self.decision = nn.Sequential(nn.Linear(3, 32), nn.Dropout(.1), nn.Tanh(),
                                      nn.Linear(32, 32), nn.Dropout(.1), nn.Tanh(),
                                      nn.Linear(32, 1))
        self.logit = nn.Parameter(torch.zeros(3))
        self.convolutions = [layer for layer in self.modules() if hasattr(layer, 'store_grad')
                             and hasattr(layer, 'grads')]
        for layer in self.convolutions:
            # The release stores these as ordinary tensors. Include them in
            # the best-epoch checkpoint along with its associative memories.
            for name in ('grads', 'f_grads'):
                value = getattr(layer, name)
                delattr(layer, name)
                layer.register_buffer(name, value)
            layer.register_buffer('q_ema', torch.zeros(layer.W.shape[0]))

    def branches(self, x):
        a = self.time_head(self.time.forward_time(x)[:, :3]).squeeze(-1)
        b = self.joint_head(self.joint(x, mask='all_true')[:, -1])
        for layer in self.convolutions:
            layer.q_ema = layer.q_ema.detach()
        return a, b

    def forward(self, x, gyro):
        a, b = self.branches(x)
        return (a+b)*.5  # Authors use the static mean for offline validation.

    def remember_gradients(self):
        with torch.no_grad():
            for layer in self.convolutions:
                layer.store_grad()

    def optimizers(self, lr):
        experts = [p for name, p in self.named_parameters()
                   if p.requires_grad and name != 'logit' and not name.startswith('decision.')]
        return (torch.optim.AdamW(experts, lr=lr),
                torch.optim.Adam([self.logit], lr=.001),
                torch.optim.Adam(self.decision.parameters(), lr=.001))

    def update_gate(self, a, b, y, opt_weight, opt_decision, *, online):
        a, b = a.detach(), b.detach()

        def weight_step():
            opt_weight.zero_grad()
            mix = torch.lerp(b, a, self.logit.sigmoid())
            (mix-y).square().mean().backward()
            opt_weight.step()

        if not online:
            weight_step()
        weight = self.logit.detach().sigmoid()
        inputs = torch.stack((weight*a, (1-weight)*b, y), dim=-1)
        bias = self.decision(inputs).squeeze(-1)
        mix = torch.lerp(b, a, (self.logit.detach()+bias).sigmoid())
        opt_decision.zero_grad()
        (mix-y).square().mean().backward()
        opt_decision.step()
        if online:
            weight_step()
        return bias.detach()


def replay(model, x, y, ticks, horizon, seed):
    """Issue every 10 ms; a target arriving now may affect the following tick."""
    torch.manual_seed(seed)
    model.eval()
    model.decision.train()  # The reference optimizer uses decision-network dropout.
    with torch.no_grad():
        model.logit.zero_()
    expert, weight, decision = model.optimizers(.001)
    bias = torch.zeros(3)
    issued_a = torch.empty_like(y)
    issued_b = torch.empty_like(y)
    outputs = torch.empty_like(y)
    np.testing.assert_array_equal(np.diff(ticks), 1)
    for i in range(len(x)):
        j = i-horizon
        if j < 0:
            with torch.no_grad():
                a, b = model.branches(x[i:i+1])
        else:
            assert ticks[j]+horizon == ticks[i]
            # In eval mode the encoders have no sample-to-sample coupling.
            # Compute the current and mature windows together under one expert state.
            a, b = model.branches(x[[i,j]])
        with torch.no_grad():
            issued_a[i], issued_b[i] = a[0], b[0]
            outputs[i] = torch.lerp(b[0], a[0], (model.logit+bias).sigmoid())
        if j >= 0:
            expert.zero_grad()
            loss = (a[1]-y[j]).square().mean() + (b[1]-y[j]).square().mean()
            loss.backward()
            expert.step()
            model.remember_gradients()
            bias = model.update_gate(issued_a[j], issued_b[j], y[j], weight, decision, online=True)
    return outputs.numpy()
