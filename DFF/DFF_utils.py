# reference: https://github.com/michaelzcjia/smart_predict_optimize/blob/master/HelperFunctions.py
import numpy  as np 
import cvxpy as cp
import torch 
from torch import nn 

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = None  # ShortestPathSolverGRB 需要 Gurobi 许可证，未安装时跳过



def CreateShortestPathConstraints(gridsize):
    '''
    Generate constraints for the nxn grid shortest path problem. 
    Each node in the grid has a constraint where the LHS is the inflows - outflows and the RHS is the desired flow.
    The desired flow is 0 for all nodes except for the start node where it's -1 and end node where it's 1
    
    Parameters:
        int gridsize: Size of each dimension in grid
        
    Returns:
        np.array A: Flow matrix of shape [num_nodes, num_edges]. 
                Aij is -1 if the edge j is an outflow of node i 
                    and 1 if edge edge j is an inflow of node i
        np.array b: RHS of constraints [num_nodes]
    '''
    # define node and edge sizes
    num_nodes = gridsize ** 2
    num_directional_edges = (num_nodes - gridsize) # num vertical edges and num horizontal edges
    num_edges = num_directional_edges * 2 # sum vertical and horizontal edges together
    
    # initialize empty A and B arrays
    A = np.zeros((num_nodes, num_edges), np.int8)
    b = np.zeros(num_nodes, np.int8)
    
    # fill in flow matrix
    # nodes are ordered by rows. ex. in a 3x3 grid the first rows nodes are indices 1,2,3 and second row is 4,5,6
    # horizontal edges are enumerated first and then vertical edges
    horizontaledgepointer = 0
    verticaledgepointer = 0
    for i in range(num_directional_edges):
        # update flow matrix for horizontal edges
        outnode = horizontaledgepointer
        innode = horizontaledgepointer + 1
        
        A[outnode, i] = -1
        A[innode, i] = 1
        horizontaledgepointer += 1
        if (horizontaledgepointer + 1) % gridsize == 0:# node is at right edge of the grid so  go to next row
            horizontaledgepointer += 1
        
        # update flow matrix for vertical edges
        outnode = verticaledgepointer
        innode = verticaledgepointer + gridsize
        A[outnode, num_directional_edges + i] = -1
        A[innode, num_directional_edges + i] = 1
        verticaledgepointer += gridsize
        if verticaledgepointer + gridsize >= num_nodes:# node is at bottom edge of the grid so go to next column
            verticaledgepointer = (verticaledgepointer % gridsize) + 1
        
    # update RHS for start and end nodes
    b[0] = -1
    b[-1] = 1 
    return A, b


class ShortestPathSolver:
    '''
    Defines binary optimization problem to solve the shortest path problem with constraint matrix A 
    and Right-Hand Side b as numpy arrays
    Parameters
    ----------
    :param np.array A: constraint matrix A
    :param np.array b: Right-Hand Side of constraints
    '''
    def __init__(self, A, b):
        if A.shape[0] != b.size:
            print('invalid input')
            return
        numedges = A.shape[1]
        self.c = cp.Parameter(numedges)
        self.w = cp.Variable(numedges, nonneg=True)
        self.prob = cp.Problem(
            objective = cp.Minimize(self.c @ self.w),  
            constraints = [A @ self.w == b, self.w <= 1] # 
        ) 
        # add a trivial inequality constraint because necessary for GLPK_MI solver

    def solve(self, c):
        '''
        Solves the predefined optmiization problem with cost vector c 
        and returns the decision variable array

        :param np.array c: cost vector 
        :returns: np.array of the solution to the shortest path problem
        '''
        self.c.project_and_assign(c)
        self.prob.solve()
        return self.w.value
    

class ShortestPathSolverGRB:
    '''
    Defines binary optimization problem to solve the shortest path problem with constraint matrix A 
    and Right-Hand Side b as numpy arrays
    Parameters
    ----------
    :param np.array A: constraint matrix A
    :param np.array b: Right-Hand Side of constraints
    '''
    def __init__(self, A, b):
        if A.shape[0] != b.size:
            print('invalid input')
            return
        numedges = A.shape[1]

        self.model = gp.Model("short_path")

        self.c = self.model.addMVar(shape=(numedges,), vtype=GRB.CONTINUOUS, lb=0, name="c")  
        self.w = self.model.addMVar(shape=(numedges,), vtype=GRB.CONTINUOUS, lb=0, ub=1.0, name="w")  

        self.model.setObjective(self.c @ self.w, GRB.MINIMIZE) 
        self.model.addConstr(A @ self.w == b, "c1") 

    def solve(self, c):
        '''
        Solves the predefined optmiization problem with cost vector c 
        and returns the decision variable array

        :param np.array c: cost vector 
        :returns: np.array of the solution to the shortest path problem
        '''
        self.c.start = c
        self.c.lb = c
        self.c.ub = c
        self.model.optimize()
        return self.w.x
    
    def objVal(self):
        return self.model.objVal



def SPOLoss(solver, X, C, hat_C):
    r'''
    Computes the SPO (decision) loss   
        l^{w^\star}_{SPO}(\hat{c}, c)=c^T w^\star - z(c) \\ 
        z(c) = c^T w
 
    ShortestPathSolver solver: a shortest path solver object
    :param np.array X: Feature Matrix [n, num_features] 
    :param np.array C: 实际Cost Matrix [n, num_edges]
    :param np.array hat_C: 模型预估的 Cost Matrix [n, num_edges]

    :returns:
        SPOLoss as a float 

    '''
    W = np.apply_along_axis(solver.solve, 1, C)
    W_hat = np.apply_along_axis(solver.solve, 1, hat_C)  

    real_min_cost = np.sum(C * W, axis=1)
    pred_w_min_cost = np.sum(C * W_hat, axis=1)
    return (pred_w_min_cost - real_min_cost).mean()


def SPOplusLoss(solver, X, C, hat_C):
    '''
    Computes the SPO+ loss. This is an upper bound on the SPO loss.
    ShortestPathSolver solver: a shortest path solver object
    
    :param np.array X: Feature Matrix [n, num_features]
    :param np.array C: 实际Cost Matrix [n, num_edges]
    :param np.array hat_C: 模型预估的 Cost Matrix [n, num_edges]

    :returns: SPOLoss as a float 
    '''
    W_hat = np.apply_along_axis(solver.solve, 1, hat_C)
    W = np.apply_along_axis(solver.solve, 1, C)
    real_min_cost = np.sum(C * W, axis=1) # f^\star(c)=c^Tw
    pred_c_min_cost = np.sum(hat_C * W, axis=1) # \hat{c}^Tw^\star(c)

    W_support = np.apply_along_axis(solver.solve, 1, 2 * hat_C - C)
    support = -np.sum((2 * hat_C - C) * W_support, axis=1)
    ndr = [
       C * W_hat, C * W
    ]
    return (support + 2 * pred_c_min_cost - real_min_cost).mean(), -2 * W_support + 2 * W, ndr


def SPOplusLossO(solver, X, C, hat_C):
    pred2 = 2 * hat_C
    W_support = np.apply_along_axis(solver.solve, 1, pred2-C)
    support = np.multiply(C - pred2, W_support).sum(axis=1)
    W_star = np.apply_along_axis(solver.solve, 1, C)
    z_star = np.multiply(C, W_star).sum(axis=1)
    return (support + np.multiply(pred2, W_star).sum(axis=1) - z_star).mean()


class biasCorrectionLayer(nn.Module):
    def __init__(self, feature_dim, cost_dim, epsilon, constraction_type=None):
        super(biasCorrectionLayer, self).__init__()
        self.constraction_type = constraction_type
        self.epsilon = epsilon
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.ReLU(),
            nn.Linear(feature_dim * 4, cost_dim)
        )
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, x, hat_c):
        if self.constraction_type == 'chebyshev_distance':
            return self.chebyshev_distance_trust_range(x, hat_c)
        if self.constraction_type == 'euclidean_distance':
            return self.euclidean_distance_trust_range(x, hat_c)

        phi_x = (1 - self.epsilon) + 2 * self.epsilon * self.sigmoid(self.mlp(x))
        return phi_x * hat_c

    def chebyshev_distance_trust_range(self, x, hat_c):
        return hat_c + self.epsilon * self.tanh(self.mlp(x))

    def euclidean_distance_trust_range(self, x, hat_c):
        h_x = self.mlp(x)
        return hat_c + self.epsilon *  h_x / torch.max(1, torch.norm(h_x))

