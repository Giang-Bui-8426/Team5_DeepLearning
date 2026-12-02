"""Two independent heads/models sharing only CNN–Transformer construction code."""
import math
import torch
from torch import nn


def _initialize(self, num_features=10, window=12, d_model=64, n_heads=4, num_layers=2, dim_ff=128, dropout=0.1, cnn_kernel=3):
    if window != 12 or num_features not in (10,35) or cnn_kernel < 1 or cnn_kernel % 2 == 0 or d_model % 2 or d_model % n_heads:
        raise ValueError("Require 10 or 35 features, W=12, odd CNN kernel and compatible attention dimensions")
    self.window, self.num_features = window, num_features
    self.num_tokens = window//2
    self.cnn = nn.Sequential(nn.Conv1d(num_features, d_model, cnn_kernel, padding=cnn_kernel//2), nn.ReLU(), nn.MaxPool1d(2,stride=2))
    position = torch.arange(self.num_tokens).float().unsqueeze(1)
    frequency = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
    pe = torch.zeros(self.num_tokens, d_model)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(position * frequency), torch.cos(position * frequency)
    self.register_buffer("position", pe)
    self.layers = nn.ModuleList([
        nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout,
                                   batch_first=True, norm_first=False)
        for _ in range(num_layers)
    ])


def _encode(self,x,return_attention):
    if x.ndim != 3 or x.shape[1:] != (self.window, self.num_features):
        raise ValueError(f"Input cần [B,{self.window},{self.num_features}]")
    h = self.cnn(x.transpose(1,2)).transpose(1,2) + self.position
    attention = []
    for layer in self.layers:
        if return_attention:
            z, weights = layer.self_attn(h, h, h, need_weights=True,
                                        average_attn_weights=False)
            h = layer.norm1(h + layer.dropout1(z))
            z = layer.linear2(layer.dropout(layer.activation(layer.linear1(h))))
            h = layer.norm2(h + layer.dropout2(z))
            attention.append(weights)
        else:
            h = layer(h)
    return h[:, -1],attention


class CNNTransformerClassifier(nn.Module):
    def __init__(self,num_features=10, window=12, d_model=64, n_heads=4, num_layers=2, dim_ff=128, dropout=0.1, cnn_kernel=3):
        super().__init__()
        _initialize(self,num_features,window,d_model,n_heads,num_layers,dim_ff,dropout,cnn_kernel)
        self.classifier=nn.Linear(d_model,3)

    def forward(self,x,return_attention=False):
        h,attention=_encode(self,x,return_attention)
        logits=self.classifier(h)
        return (logits,attention) if return_attention else logits


class CNNTransformerRegressor(nn.Module):
    def __init__(self,num_features=35, window=12, d_model=64, n_heads=4, num_layers=2, dim_ff=128, dropout=0.1, cnn_kernel=3):
        super().__init__()
        _initialize(self,num_features,window,d_model,n_heads,num_layers,dim_ff,dropout,cnn_kernel)
        self.regressor=nn.Linear(d_model,1)

    def forward(self,x,return_attention=False):
        h,attention=_encode(self,x,return_attention)
        delta=self.regressor(h)
        return (delta,attention) if return_attention else delta




class CNNTransformerGuidedRegressor(CNNTransformerRegressor):
    """Regression features concatenated with trainable classifier probabilities."""
    def __init__(self, num_features=10, window=12, d_model=64, n_heads=4, num_layers=2, dim_ff=128, dropout=0.1, cnn_kernel=3):
        super().__init__(num_features,window,d_model,n_heads,num_layers,dim_ff,dropout,cnn_kernel)
        self.classifier_model=CNNTransformerClassifier(num_features,window,d_model,n_heads,num_layers,dim_ff,dropout,cnn_kernel)
        self.regressor=nn.Linear(d_model+3,1)

    def forward(self,x,return_attention=False):
        h,attention=_encode(self,x,return_attention)
        probability=self.classifier_model(x).softmax(dim=-1)
        delta=self.regressor(torch.cat((h,probability),dim=-1))
        return (delta,attention) if return_attention else delta


def _initialize_lstm(self,num_features,window,d_model,num_layers,dropout,cnn_kernel):
    if window!=12 or num_features not in (10,35) or cnn_kernel<1 or cnn_kernel%2==0:
        raise ValueError('CNN-LSTM requires W12, 10 or 35 features and odd CNN kernel')
    self.window,self.num_features=window,num_features
    self.cnn=nn.Sequential(nn.Conv1d(num_features,d_model,cnn_kernel,padding=cnn_kernel//2),nn.ReLU(),nn.MaxPool1d(2))
    self.lstm=nn.LSTM(d_model,d_model,num_layers,batch_first=True,dropout=dropout if num_layers>1 else 0.)


def _encode_lstm(self,x):
    if x.ndim!=3 or x.shape[1:]!=(self.window,self.num_features):
        raise ValueError(f'Input requires [B,{self.window},{self.num_features}]')
    sequence=self.cnn(x.transpose(1,2)).transpose(1,2)
    _,(hidden,_)=self.lstm(sequence)
    return hidden[-1]


class CNNLSTMClassifier(nn.Module):
    def __init__(self,num_features=35,window=12,d_model=64,num_layers=2,dropout=.1,cnn_kernel=3):
        super().__init__()
        _initialize_lstm(self,num_features,window,d_model,num_layers,dropout,cnn_kernel)
        self.classifier=nn.Linear(d_model,3)

    def forward(self,x):
        return self.classifier(_encode_lstm(self,x))


class CNNLSTMGuidedRegressor(nn.Module):
    def __init__(self,num_features=35,window=12,d_model=64,num_layers=2,dropout=.1,cnn_kernel=3):
        super().__init__()
        _initialize_lstm(self,num_features,window,d_model,num_layers,dropout,cnn_kernel)
        self.classifier_model=CNNLSTMClassifier(num_features,window,d_model,num_layers,dropout,cnn_kernel)
        self.regressor=nn.Linear(d_model+3,1)

    def forward(self,x):
        h=_encode_lstm(self,x)
        probability=self.classifier_model(x).softmax(dim=-1)
        return self.regressor(torch.cat((h,probability),dim=-1))
