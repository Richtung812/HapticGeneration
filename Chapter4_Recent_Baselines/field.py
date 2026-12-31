# Adapted from mmlab-cv/HapticNeuralFields src/model.py (MIT, see HNF_LICENSE)
import torch, torch.nn as nn, torch.nn.functional as FU


class HNF(nn.Module):
    def __init__(self, m_dim, n_freq=10, hidden=128, dropout_rate=0.4):
        super().__init__()
        self.m_dim = m_dim
        self.n_freq = n_freq
        self.hidden = hidden
        self.dropout_rate = dropout_rate
        self.dvf_encoding_dim = (
            1 + 2 * n_freq
        )  # direction, velocity, force encoding dimension

        self.image_encoder = nn.Linear(2, m_dim)
        self.m_ln = nn.LayerNorm(m_dim)
        self.sig_ln = nn.LayerNorm(4 * self.dvf_encoding_dim)

        self.input_dim = (
            m_dim + 4 * self.dvf_encoding_dim
        )  # material + (2*d,v,F) encodings
        self.sigma_mlp = nn.Sequential(
            nn.Linear(self.input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
        )
        self.sigma_proj = nn.Sequential(nn.Linear(hidden, 1), nn.Softplus())
        self.a_mlp = nn.Sequential(
            nn.Linear(self.input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
        )
        self.a_proj = nn.Linear(hidden, 60)

        # initialize weights with except for image encoder
        for m in self.sigma_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.a_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def positional_encoding(x, n_freq=6, include_input=True, log_sampling=True):
        if log_sampling:
            freq_bands = 2.0 ** torch.linspace(0, n_freq - 1, n_freq)
        else:
            freq_bands = torch.linspace(1.0, 2.0 ** (n_freq - 1), n_freq)

        out = [x] if include_input else []
        for freq in freq_bands:
            out.append(torch.sin(x * freq))
            out.append(torch.cos(x * freq))
        return torch.cat(out, dim=-1)

    def forward(self, I, d, v, F, t):
        """
        m: (B,M), d: (B,2), v: (B,N), F: (B,N), t: (B,N)
        Returns sigma, a: (B,N)
        """
        B, C, N = t.shape
        d = d.reshape(B, C, N, 2)  # (B,C,N,2)
        v = v.reshape(B, C, N, 1)  # (B,C,N,1)
        F = F.reshape(B, C, N, 1)  # (B,C,N,1)
        signals_encoding = self.positional_encoding(
            torch.cat([d, v, F], dim=-1), n_freq=self.n_freq, include_input=True
        )  # (B,C,N, 1+2*n_freq)*2
        signals_encoding = self.sig_ln(signals_encoding)

        # add dropout to signals_encoding for regularization
        signals_encoding = FU.dropout(signals_encoding, p=0.2, training=self.training)

        m = self.image_encoder(I)
        m = m[:, None, None, :].expand(B, C, N, self.m_dim)  # (B,C,N,M)
        m = self.m_ln(m)

        r_feat = torch.cat(
            [m, signals_encoding], dim=-1
        )  # (B,C,N,M + 3*dvf_encoding_dim)

        # if torch.randint(0, 10, (1,)) % 2 == 0 and self.training:
        #     r_feat = torch.cat([m, signals_encoding], dim=-1)               # (B,C,N,M + 3*dvf_encoding_dim)
        # else:
        #     r_feat = torch.cat([signals_encoding, m], dim=-1)      # (B,C,N,M + 3*dvf_encoding_dim)

        sigma = self.sigma_mlp(r_feat)  # (B, C, N, input_dim)
        sigma = self.sigma_proj(sigma)  # (B, C, N, 1)
        a = self.a_mlp(r_feat)  # (B, C, N, input_dim)
        a = self.a_proj(a)  # (B, C, N, 1)

        sigma = sigma.reshape(B, C, N, 1)
        a = a.reshape(B, C, N, 60)
        return a, sigma  # (B,C,N), (B,C,N)
