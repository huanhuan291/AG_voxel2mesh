import torch
import torch.nn as nn
from external.voxel2mesh.utils.utils_voxel2mesh.graph_conv import GraphConv

class P2M_ResGCN(nn.Module):
    def __init__(self, in_features, hidden_dim, out_features, num_layers=14, batch_norm=False):
        super(P2M_ResGCN, self).__init__()
        
        self.layers = nn.ModuleList()
        self.layers.append(GraphConv(in_features, hidden_dim, batch_norm=batch_norm))
        
        for _ in range(num_layers - 2):
            self.layers.append(GraphConv(hidden_dim, hidden_dim, batch_norm=batch_norm))
            
        self.coord_pred = GraphConv(hidden_dim, out_features, batch_norm=batch_norm)
        
        self.res_indices = [2, 4, 6, 8, 10, 12]
        self.act = nn.ReLU()

    def forward(self, features, A, D, vertices, faces):
        activations = []
        h = features
        
        for idx, layer in enumerate(self.layers):
            h = layer(h, A, D, vertices, faces)
            h = self.act(h)
            
            if idx in self.res_indices and len(activations) >= 2:
                h = (h + activations[-2]) * 0.5
                
            activations.append(h)
            
        delta_v = self.coord_pred(h, A, D, vertices, faces)
        return h, delta_v

class P2M_Feature2VertexLayer(nn.Module):
    def __init__(self, in_features, out_features=3, hidden_dim=128):
        super(P2M_Feature2VertexLayer, self).__init__()
        self.p2m_gcn = P2M_ResGCN(in_features, hidden_dim, out_features)

    def forward(self, features, A, D, vertices, faces):
        _, delta_v = self.p2m_gcn(features, A, D, vertices, faces)
        return delta_v