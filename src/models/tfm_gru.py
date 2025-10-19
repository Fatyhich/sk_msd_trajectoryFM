import torch
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import ot as pot
import torchdyn
from torchdyn.core import NeuralODE
import pytorch_lightning as pl
from torch import optim
import torch.functional as F
from clearml import Logger as ClearMLLogger
ClearMLLogger = None

from src.utils.visualize import *
from src.utils.metric_calc import *
from src.utils.sde import SDE

from src.models.components.positional_encoding import *
from src.models.components.mlp import * 
from src.models.components.sde_func_solver import *
from src.models.components.grad_util import *


class GRU_conditional_memory(torch.nn.Module):
    """GRU over history; MLP heads predict x1 and Δt."""
    def __init__(self,
                 dim,
                 memory,
                 out_dim=None,
                 treatment_cond = 0,
                 w=64,
                 hidden_size=128,
                 num_layers=1,
                 time_varying=True,
                 conditional=True,
                 time_dim=NUM_FREQS * 2,
                 clip=None):
        super().__init__()
        self.dim = dim
        self.treatment_cond = treatment_cond
        self.memory = memory
        self.time_varying = time_varying
        self.conditional = conditional
        self.clip = clip

        self.time_dim = (time_dim if time_varying else 0)
        self.cond_dim = (treatment_cond if conditional else 0)

        # GRU, вход — последовательность из `memory` векторов размерности `dim`
        self.gru = torch.nn.GRU(
            input_size=dim, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True
        )

        # Голова, принимает: [x_now(dim), cond(cond_dim), t_enc(time_dim), h_gru(hidden_size)]
        in_head = dim + self.cond_dim + self.time_dim + hidden_size
        self.out_dim = (out_dim if out_dim is not None else dim) + 1  # +1 для Δt до t1
        self.head = torch.nn.Sequential(
            torch.nn.Linear(in_head, w),
            torch.nn.SELU(),
            torch.nn.Linear(w, w),
            torch.nn.SELU(),
            torch.nn.Linear(w, self.out_dim),
        )

    def encoding_function(self, time_tensor):
        return positional_encoding_tensor(time_tensor) if self.time_varying else None

    def _split_fields(self, x):
        """
        В training_step подаётся in_tensor = [x_now(dim), x0_class, t_model(1)].
        Внутри x0_class: [cond, history_flat(memory*dim)].
        """
        t = x[:, -1]                                    # (B,)
        body = x[:, :-1]                                # (B, dim + cond + mem*dim)
        x_now = body[:, :self.dim]                      # (B, dim)
        rest = body[:, self.dim:]                       # (B, cond + mem*dim)

        cond = None
        hist_flat = rest
        if self.conditional and self.cond_dim > 0:
            cond = rest[:, :self.cond_dim]              # (B, cond)
            hist_flat = rest[:, self.cond_dim:]         # (B, mem*dim)

        # reshape history -> (B, memory, dim)
        hist_seq = hist_flat.view(-1, self.memory, self.dim)
        return x_now, cond, t, hist_seq

    def forward_train(self, x):
        # разбор полей
        x_now, cond, t, hist_seq = self._split_fields(x)
        # GRU "сжимает" историю в скрытое состояние
        _, hN = self.gru(hist_seq)                      # hN: (num_layers, B, H)
        hN = hN[-1]                                     # (B, H)

        # тайм-энкодинг
        if self.time_varying:
            t_enc = self.encoding_function(t).reshape(-1, self.time_dim)
        else:
            t_enc = torch.zeros(x.size(0), 0, device=x.device, dtype=x.dtype)

        feats = [x_now, t_enc, hN] if cond is None else [x_now, cond, t_enc, hN]
        out = self.head(torch.cat(feats, dim=1))        # (B, dim+1)
        # вернём формат как у MLP_conditional_memory.forward_train:
        # [x1_pred(dim),  ..., Δt_pred(1)]  и прокинем класс/историю как есть
        # Для совместимости склеим: [x1_pred, x0_class, Δt_pred]
        x0_class = x[:, self.dim:-1]
        return torch.cat([out[:, :self.dim], x0_class, out[:, -1:].contiguous()], dim=1)

    def forward(self, x):
        """Как в исходном модуле: вычислить v_t = (x1_pred - x_now) / Δt_pred."""
        x1 = self.forward_train(x)
        x1_coord = x1[:, :self.dim]
        x_now = x[:, :self.dim]
        dt_pred = x1[:, -1]
        if self.clip is None:
            vt = (x1_coord - x_now) / dt_pred
        else:
            vt = (x1_coord - x_now) / torch.clip(dt_pred, min=self.clip)
        return torch.cat([vt, torch.zeros_like(x[:, self.dim:-1])], dim=1)


class GRU_Noise_Baseline(nn.Module):
    def __init__(self, 
                 treatment_cond,
                 memory=3, # can increase / tune to see effect
                 dim=2, 
                 w=64, 
                 time_varying=True, 
                 conditional=True,
                 lr=1e-6,
                 sigma = 0.1, 
                 loss_fn = mse_loss,
                 metrics = ['mse_loss', 'l1_loss'],
                 implementation = "ODE", # can be SDE
                 sde_noise = 0.1,
                 clip = None,
                 naming = None,

                 ):
        super().__init__()
        self.flow_model = GRU_conditional_memory(
            dim=dim, treatment_cond=treatment_cond, memory=memory,
            w=w, time_varying=time_varying, conditional=conditional,
            clip=clip, hidden_size=512, num_layers=3
        )

        self.noise_model = GRU_conditional_memory(
                dim=dim, treatment_cond=treatment_cond, memory=memory,
                w=w, time_varying=time_varying, conditional=conditional,
                clip=clip, hidden_size=512, num_layers=3
            )
        self.dim = dim
        self.treatment_cond = treatment_cond
        self.memory = memory
        self.w = w
        self.time_varying = time_varying
        self.conditional = conditional
        self.lr = lr
        self.sigma = sigma
        self.sde_noise = sde_noise
        self.clip = clip
        self.loss_fn = loss_fn
        self.metrics = list(metrics)
        self.implementation = implementation
        self.naming = naming or f"GRU_Noise_Baseline_{implementation}" + (f"_Memory_{memory}" if memory>1 else "")

    def __convert_tensor__(self, tensor):
            return tensor.to(torch.float32)
        
    def __x_processing__(self, x0, x1, t0, t1):
            # squeeze xs (prevent mismatch)
            x0 = x0.squeeze(0)
            x1 = x1.squeeze(0)
            t0 = t0.squeeze()
            t1 = t1.squeeze()

            t = torch.rand(x0.shape[0],1).to(x0.device)
            mu_t = x0 * (1 - t) + x1 * t
            data_t_diff = (t1 - t0).unsqueeze(1)
            x = mu_t + self.sigma * torch.randn(x0.shape[0], self.dim).to(x0.device)

            ut = (x1 - x0) / (data_t_diff + 1e-4)
            t_model = t * data_t_diff + t0.unsqueeze(1)
            futuretime = t1 - t_model

            return x, ut, t_model, futuretime, t