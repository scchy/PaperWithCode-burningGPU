# python3
# Author: Chengchao.Sun
# ===========================================================================================


from DFF_utils import CreateShortestPathConstraints, ShortestPathSolver, SPOLoss, SPOplusLoss, biasCorrectionLayer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import torch 
from torch import nn 
from torch.optim import Adam
import numpy  as np 
import cvxpy as cp
from tqdm import tqdm


# ----------------------------------------------------------------------------------------------
# 生成数据

def generate_data(n=5000, p=5, deg=2, one_line_nodes=5, epsilon=0.5):
    d = one_line_nodes * (one_line_nodes - 1) * 2
    # x_i \sim N(0, I_p) 
    x = np.random.normal(0, 1, size=[n, p]) 
    # B^\star \in \mathbf{R}^{d \times p}
    B_star = np.random.binomial(n=1, p=0.5, size=[d, p]) 
    noise = np.random.uniform(1-epsilon, 1+epsilon, size=[n, d]) 
    # c \in \mathbf{R}^{d}
    c_arr =  (((1/np.sqrt(p) * x.dot(B_star.T)) + 3) ** deg + 1) * noise
    return x, c_arr


nodes = 5
d = 40  # 内边数
p = 5 # 特征数量
epsilon = 0.5
deg = 2
x, c_arr = generate_data(n=5000, p=p, deg=deg, one_line_nodes=nodes, epsilon=epsilon)

# split and train
X_train, X_test, y_train, y_tes = train_test_split(x, c_arr, test_size=0.2, random_state=202505)


# ----------------------------------------------------------------------------------------------
# A [num_nodes=5*5, num_edges=5*4*2]
# b [num_nodes=5*5]
A, b = CreateShortestPathConstraints(p)
print(A.shape, b.shape, A[1, :][:2], A[1, :][24]) # (25, 40) (25,) [ 1 -1] -1
solver = ShortestPathSolver(A, b)


tree_model_list = []
test_pred = []
for d_i in range(y_train.shape[1]):
    rd_tree = RandomForestRegressor(n_estimators=100, max_features=1/3)
    rd_tree.fit(X_train, y_train[:, d_i])
    hat_y_test = rd_tree.predict(X_test)
    tree_model_list.append(rd_tree)
    test_pred.append(hat_y_test)


hat_c = np.r_[test_pred].T
l_ = SPOLoss(solver, X_test, y_tes, hat_c)
l_p_org, hat_c_partial, ndr_i = SPOplusLoss(solver, X_test, y_tes, hat_c)
org_ndr = (ndr_i[0] - ndr_i[1]).sum()/np.abs(ndr_i[1]).sum()
SPOloss = (ndr_i[0].sum(axis=1) - ndr_i[1].sum(axis=1)).mean()
print(f'ORG SPOLossPlus={l_p_org:.3f} org_ndr={org_ndr:.3f}')
 
org_rmse = np.sqrt(np.mean((y_tes - hat_c) ** 2))
epsilon_ = 0.5
final_info = []
c_layer = biasCorrectionLayer(x.shape[1], c_arr.shape[1], epsilon=epsilon_)
opt = Adam(c_layer.parameters(), lr=0.01)
mse_func = nn.MSELoss()

for n in range(20):
    tilde_c = c_layer(torch.tensor(X_test).float(), torch.tensor(hat_c).float())

    l_p, tilde_c_partial, ndr_t = SPOplusLoss(solver, X_test, y_tes, tilde_c.detach().numpy())
    ndr_ti = (ndr_t[0] - ndr_t[1]).sum()/np.abs(ndr_t[1]).sum()

    loss_ = (tilde_c * torch.tensor(tilde_c_partial).float()).mean(dim=0).mean() + \
        0.1 * torch.norm(tilde_c - torch.tensor(hat_c).float())/tilde_c.shape[0] 
    opt.zero_grad()
    loss_.backward()
    opt.step()
    
    d_i = (tilde_c / torch.tensor(hat_c).float()).mean()
    print(f'{n=} SPOLossPlus={l_p:.3f} ndr={ndr_ti:.3f} D_i={d_i:.5f} ([0.5, 1.5])')
    if d_i < 0.5 or d_i > 1.5:
        break


final_tilde_c_rmse = np.sqrt(np.mean((y_tes - tilde_c.detach().numpy()) ** 2))
import pandas as pd 

pd.DataFrame(
    [
        [l_p_org, org_ndr, 1 , org_rmse],
        [l_p, ndr_ti, d_i.cpu().detach().item(), final_tilde_c_rmse]
    ],
    columns=['SPOLossPlus', 'ndr', 'D_i', 'RMSE']
).to_csv('./res.csv', index=False)





