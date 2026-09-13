from torch import nn
import torch
import torch.nn.functional as F
from torch.nn import MultiheadAttention

class CMAF(nn.Module):
    """
    Cross-Modal Attention Fusion (CMAF) module for integrating image and tabular features.
    """
    def __init__(self,img_dim,tab_dim,hid_dim,heads=2,dropout=0.2):
        """
        Initializes the CMAF module.
        
        Args:
        img_dim: int, the dimension of the image features.
        tab_dim: int, the dimension of the tabular features.
        hid_dim: int, the dimension of the hidden layer.
        heads: int, the number of heads in the multi-head attention layer.
        dropout: float, the dropout rate.
        """
        super().__init__()

        # Linear projections for image and tabular features to hidden dimension
        self.fi0 = nn.Conv3d(img_dim[1],hid_dim,kernel_size=2,stride=2)
        self.fi1=nn.Linear((img_dim[2]//2)*(img_dim[3]//2)*(img_dim[4]//2),560)
        self.fi2=nn.Linear(hid_dim,tab_dim[2])

        self.ft1=nn.Linear(tab_dim[2],hid_dim)
        # self.ft1 = nn.Conv3d(tab_dim[1], hid_dim, kernel_size=2, stride=2)
        self.ft2=nn.Linear(hid_dim,tab_dim[2])



        # Linear layers for generating query (Q), key (K), and value (V) for image and tabular features
        self.conv_i1 = nn.Linear(hid_dim, hid_dim) # Q for image
        self.conv_i2 = nn.Linear(hid_dim, hid_dim) # K for image
        self.conv_i3 = nn.Linear(hid_dim, hid_dim) # V for image
        self.conv_t1 = nn.Linear(hid_dim, hid_dim) # Q for tabular
        self.conv_t2 = nn.Linear(hid_dim, hid_dim) # K for tabular
        self.conv_t3 = nn.Linear(hid_dim, hid_dim) # V for tabular

        # Multi-head attention layers for cross-modal attention fusion
        self.self_attn_V = MultiheadAttention(hid_dim, heads,dropout=dropout)
        self.self_attn_T = MultiheadAttention(hid_dim, heads,dropout=dropout)
        self.mlp_1 = nn.Linear(3*tab_dim[2],1024)
        self.relu = nn.ReLU(inplace=True)
        self.mlp_2 = nn.Linear(1024,tab_dim[2])
        self.gate1 = nn.Sequential(
            nn.Conv1d(tab_dim[2],tab_dim[2],kernel_size=1,stride=1),
            nn.ReLU(),
            nn.Conv1d(tab_dim[2], tab_dim[2], kernel_size=1, stride=1),
            nn.Tanh()
        )
        self.gate2 = nn.Sequential(
            nn.Conv1d(tab_dim[2], tab_dim[2], kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Conv1d(tab_dim[2], tab_dim[2], kernel_size=1, stride=1),
            nn.Tanh()
        )
    def forward(self,i,t):
        """
        Forward pass of the CMAF module.
        
        Args:
            i: torch.Tensor, the image feature tensor of shape (batch_size, img_dim).
            t: torch.Tensor, the tabular feature tensor of shape (batch_size, tab_dim).
        
        Returns:
            torch.Tensor: Concatenated output feature of shape (batch_size, 2*hid_dim).
        """
        
        # Project input features into hidden space
        # i = self.fi0(i)
        # i = i.reshape(i.size(0),-1)
        i_ = self.fi0(i) # Transformed image feature
        # print(i_.shape)
        ###
        # print(i1.shape)
        i_ = i_.reshape(i_.size(0),i_.size(1),-1)
        i_ = self.fi1(i_)
        # print(i_.shape)
        i_ = F.relu(i_)  # ReLU activation
        i_ = i_.permute(0,2,1)
        ###
        # t_ = t.view(t.size(0),-1)
        t_ = self.ft1(t) # Transformed tabular feature
        t_=F.relu(t_) # ReLU activation
        t_ = t_.reshape(t_.size(0),t_.size(1),-1)
        # Residual connections for later addition
        residual_i_ = i_
        residual_t_ = t_

        # Computer queries, keys, and values for image and tabular features
        v1 = F.relu(self.conv_i1(i_)) # Q for image
        k1 = F.relu(self.conv_i2(i_)) # K for image
        q1 = F.relu(self.conv_i3(i_)) # V for image
        v1 = v1.permute(1, 0, 2)
        k1 = k1.permute(1, 0, 2)
        q1 = q1.permute(1, 0, 2)
        # print(v1.shape)
        # print(k1.shape)
        v2 = F.relu(self.conv_t1(t_)) # Q for tabular
        k2 = F.relu(self.conv_t2(t_)) # K for tabular
        q2 = F.relu(self.conv_t3(t_)) # V for tabular
        v2 = v2.permute(1, 0, 2)
        k2 = k2.permute(1, 0, 2)
        q2 = q2.permute(1, 0, 2)
        # print(q2.shape)
        # Apply cross-modal attention fusion
        V_ = self.self_attn_V(q2, k1, v1)[0] # Tabular attending to image features
        # print(V_.shape)
        T_ = self.self_attn_T(q1, k2, v2)[0] # Image attending to tabular features
        # print(V_.shape)
        # print(residual_i_)
        # Add residual connections
        V_ = V_ + residual_i_.permute(1,0,2)
        T_ = T_ + residual_t_.permute(1,0,2)

        # Project back to original feature space
        V_ = self.fi2(V_)
        # print(V_.shape)
        T_ = self.ft2(T_)
        V_ = V_.permute(1,2,0)
        # print(f"before {V_.shape}")
        # V_ = V_.squeeze(0)
        # print(V_.shape)
        T_ = T_.permute(1,2,0)
        # print(T_.shape)
        # T_ = T_.squeeze(0)
        # Concatenate the fused features from both modalities
        # return torch.cat((V_,T_),1)
        result = self.gate1(V_)*V_+self.gate2(T_)*T_
        # print(f"result shape {T_.shape}")
        result = torch.concat((V_,T_,result),dim=1)
        # result = result.mean(dim=1)
        # print(result.shape)
        result = result.permute(0,2,1)
        result = self.mlp_1(result)
        result = self.relu(result)
        result = self.mlp_2(result)
        # print((result.shape))
        # result = result.mean(dim=1)
        # return  result.permute(0,2,1)
        return result.view(t.size(0),-1,t.size(2)),V_,T_
        # return V_+T_