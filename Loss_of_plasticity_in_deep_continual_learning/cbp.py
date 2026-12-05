# python3
# Create Date: 2024-11-01
# Reference: https://github.com/shibhansh/loss-of-plasticity/blob/main/lop/algos/cbp.py
# =============================================================================================================

import sys 
import torch 
from torch.nn import functional as F 
from torch import optim 
from math import sqrt


class GnT(object):
    """ 
    Generate-and-Test algorithm for feed forward neural networks, based on maturity-threshold based replacement
    reference: https://github.com/shibhansh/loss-of-plasticity/blob/main/lop/algos/gnt.py
    """ 
    def __init__(
            self,
            net,
            hidden_activation,
            opt,
            decay_rate=0.99,
            replacement_rate=1e-4,
            init='kaiming',
            device="cpu",
            maturity_threshold=20,
            util_type='contribution',
            loss_func=F.mse_loss,
            accumulate=False
        ):
        super(Gnt, self).__init__()
        self.device = device
        self.net = net
        self.num_hidden_layers = int(len(self.net)/2)
        self.loss_func = loss_func
        self.accumulate = accumulate
        
        self.opt = opt 
        self.opt_type = 'sgd'
        if isinstance(self.opt, AdamGnT):
            self.opt_type = 'adam'
        
        # Define the hyper-parameters of the algorithm
        self.replacement_rate = replacement_rate
        self.decay_rate = decay_rate
        self.maturity_threshold = maturity_threshold
        self.util_type = util_type
        
        # Utility of all features/neurons
        self.util = [torch.zeros(self.net[i*2].out_features).to(self.device) for i in range(self.num_hidden_layers)]
        self.bias_corrected_util = [
            torch.zeros(self.net[i * 2].out_features).to(self.device) for i in range(self.num_hidden_layers)
        ]
        self.ages = [torch.zeros(self.net[i * 2].out_features).to(self.device) for i in range(self.num_hidden_layers)]
        self.m = torch.nn.Softmax(dim=1)
        self.mean_feature_act = [torch.zeros(self.net[i * 2].out_features).to(self.device) for i in range(self.num_hidden_layers)]
        self.accumulated_num_features_to_replace = [0 for i in range(self.num_hidden_layers)]

        # Calculate uniform distribution's bound for random feature initialization
        if hidden_activation == 'selu':
            init = 'lecun'
        
        self.bounds = self.compute_bounds(hidden_activation=hidden_activation, init=init)
        
    def compute_bounds(self, hidden_activation, init='kaiming'):
        if hidden_activation in ['swish', 'elu']: 
            hidden_activation = 'relu'
        if init == 'default':
            bounds = [
                sqrt(1/self.net[i*2].in_features) for i in range(self.num_hidden_layers)
            ]
        elif init == 'xavier':
            bounds = [
                torch.nn.init.calculate_gain(nonlinearity=hidden_activation) *
                sqrt(6 / (self.net[i * 2].in_features + self.net[i * 2].out_features))
                for i in range(self.num_hidden_layers)
            ]
        elif init == 'lecun':
            bounds = [sqrt(3 / self.net[i * 2].in_features) for i in range(self.num_hidden_layers)]
        else:
            bounds = [torch.nn.init.calculate_gain(nonlinearity=hidden_activation) *
                      sqrt(3 / self.net[i * 2].in_features) for i in range(self.num_hidden_layers)]
        bounds.append(1 * sqrt(3 / self.net[self.num_hidden_layers * 2].in_features))
        return bounds

    @torch.no_grad()
    def update_utility(self, layer_idx=0, features=None, next_features=None):
        self.util[layer_idx] *= self.decay_rate
        # Adam-stle bias correction
        bias_correction = 1 - self.decay_rate ** self.ages[layer_idx]
        
        self.mean_feature_act[layer_idx] *= self.decay_rate
        self.mean_feature_act[layer_idx] -= -(1 - self.decay_rate) * features.mean(dim=0)
        bias_corrected_act = self.mean_feature_act[layer_idx] / bias_correction
        
        current_layer = self.net[layer_idx * 2]
        next_layer = self.net[layer_idx * 2 + 2]
        output_wight_mag = next_layer.weight.data.abs().mean(dim=0)
        input_wight_mag = current_layer.weight.data.abs().mean(dim=1)
        
        if self.util_type == 'weight':
            new_util = output_wight_mag
        elif self.util_type == 'contribution':
            new_util = output_wight_mag * features.abs().mean(dim=0)
        elif self.util_type == 'adaptation':
            new_util = 1 / input_wight_mag
        elif self.util_type == 'zero_contribution':
            new_util = output_wight_mag * (features - bias_corrected_act).abs().mean(dim=0)
        elif self.util_type == 'adaptable_contribution':
            new_util = output_wight_mag * (features - bias_corrected_act).abs().mean(dim=0) / input_wight_mag
        elif self.util_type == 'feature_by_input':
            input_wight_mag = self.net[layer_idx*2].weight.data.abs().mean(dim=1)
            new_util = (features - bias_corrected_act).abs().mean(dim=0) / input_wight_mag
        else:
            new_util = 0
    
        self.util[layer_idx] += (1 - self.decay_rate) * new_util
        # Adam-style bias correction
        self.bias_corrected_util[layer_idx] = self.util[layer_idx] / bias_correction
        if self.util_type == 'random':
            self.bias_corrected_util[layer_idx] = torch.rand(self.util[layer_idx].shape) 

    def test_features(self, features):
        """
        params: features: Activation value in the neural network
        return: 
            features tp replace in each layer, Number of features to replace in each layer. 
        """
        features_to_replace = [torch.empty(0, dtype=torch.long).to(self.device) for _ in range(self.num_hidden_layers)]
        num_features_to_replace = [0 for _ in range(self.num_hidden_layers)]
        if self.replacement_rate == 0:
            return features_to_replace, num_features_to_replace
        
        for i in range(self.num_hidden_layers):
            self.ages[i] += 1
            self.update_utility(layer_idx=i, features=features[i])
            # find the no. of features to replace
            eligible_feature_indices = torch.where(self.ages[i] > self.maturity_threshold)[0]
            if eligible_feature_indices.shape[0] == 0:
                continue
            num_new_features_to_replace = self.replacement_rate * eligible_feature_indices.shape[0]
            self.accumulated_num_features_to_replace[i] += num_features_to_replace
            
            # Case when the number of features to be replaced is between 0 and 1.
            if self.accumulate:
                num_new_features_to_replace = int(self.accumulated_num_features_to_replace[i])
                self.accumulated_num_features_to_replace[i] -= num_new_features_to_replace
            else:
                if num_new_features_to_replace < 1:
                    if torch.rand(1) <= num_features_to_replace:
                        num_new_features_to_replace = 1
                num_new_features_to_replace = int(num_new_features_to_replace)
    
            if num_new_features_to_replace == 0:
                continue
            
            # Find features to replace in the current layer
            new_features_to_replace = torch.topk(-self.bias_corrected_util[i][eligible_feature_indices],
                                                 num_new_features_to_replace)[1]
            new_features_to_replace = eligible_feature_indices[new_features_to_replace]
            
            # initialize utility for new features 
            self.util[i][new_features_to_replace] = 0
            self.mean_feature_act[i][new_features_to_replace] = 0.
            
            features_to_replace[i] = new_features_to_replace
            num_features_to_replace[i] = num_new_features_to_replace
        return features_to_replace, num_features_to_replace

    @torch.no_grad()
    def gen_new_feature(self, features_to_replace, num_features_to_replace):
        """
        Generate new features: Reset input and output weights for low utility features 
        """
        for i in range(self.num_hidden_layers):
            if num_features_to_replace[i] == 0:
                continue 
            current_layer = self.net[i * 2]
            next_layer = self.net[i * 2 + 2]
            current_layer.weight.data[features_to_replace[i], :] *= 0.0 
            # noinspection PyArgument
            current_layer.weight.data[features_to_replace[i], :] += \
                torch.empty(num_features_to_replace[i], current_layer.in_features).uniform_(
                    -self.bounds[i], self.bounds[i]
                ).to(self.device) 
            current_layer.bias.data[features_to_replace[i]] *= 0
            
            # Update bias to correct for removed features and set the outgoing weights and ages to zero
            next_layer.bias.data += (
                next_layer.weight.data[:, features_to_replace[i]] * self.mean_feature_act[i][features_to_replace[i]] /
                (1 - self.decay_rate ** self.ages[i][features_to_replace[i]])
            ).sum(dim=1)
            
            next_layer.weight.data[:, features_to_replace[i]] = 0 
            self.ages[i][features_to_replace[i]] = 0 

    def update_optim_params(self, features_to_replace, num_features_to_replace):
        # Update Optimizer's state
        if self.opt_type == 'adam':
            for i in range(self.num_hidden_layers):
                # input weights
                if num_features_to_replace[i] == 0:
                    continue
                self.opt.state[self.net[i * 2].weight]['exp_avg'][features_to_replace[i], :] = 0.0
                self.opt.state[self.net[i * 2].bias]['exp_avg'][features_to_replace[i]] = 0.0
                self.opt.state[self.net[i * 2].weight]['exp_avg_sq'][features_to_replace[i], :] = 0.0
                self.opt.state[self.net[i * 2].bias]['exp_avg_sq'][features_to_replace[i]] = 0.0
                self.opt.state[self.net[i * 2].weight]['step'][features_to_replace[i], :] = 0
                self.opt.state[self.net[i * 2].bias]['step'][features_to_replace[i]] = 0
                # output weights
                self.opt.state[self.net[i * 2 + 2].weight]['exp_avg'][:, features_to_replace[i]] = 0.0
                self.opt.state[self.net[i * 2 + 2].weight]['exp_avg_sq'][:, features_to_replace[i]] = 0.0
                self.opt.state[self.net[i * 2 + 2].weight]['step'][:, features_to_replace[i]] = 0
    
    def gen_and_test(self, features):
        """
        Perform generate-and-test
        :param features: activation of hidden units in the neural network
        """
        if not isinstance(features, list):
            print('features passed to generate-and-test should be a list')
            sys.exit()
        features_to_replace, num_features_to_replace = self.test_features(features=features)
        self.gen_new_features(features_to_replace, num_features_to_replace)
        self.update_optim_params(features_to_replace, num_features_to_replace)


class ContinualBackprop:
    """
    The Continual Backprop algorithm, used in https://arxiv.org/abs/2108.06325v3
    """
    def __init__(
            self, 
            net,
            setp_size=0.001,
            loss='mse',
            opt='sgd',
            beta=0.9,
            beta_2=0.999,
            replacement_rate=0.001,
            decay_rate=0.9,
            device='cpu',
            maturity_threshold=100,
            util_type='contribution',
            init='kaiming',
            accumulate=False,
            momentum=0,
            outgoing_random=False,
            weight_decay=0
        ):
        self.net = net
        # define the optimizer
        if opt == 'sgd':
            self.opt = optim.SGD(self.net.parameters(), lr=step_size, momentum=momentum, weight_decay=weight_decay)
        elif opt == 'adam':
            self.opt = AdamGnT(self.net.parameters(), lr=step_size, betas=(beta, beta_2), weight_decay=weight_decay)
        
        # define the loss function 
        self.loss_func = {'nll': F.cross_entropy, 'mse': F.mse_loss}[loss]
        
        # a placeholder
        self.previous_features = None 
        
        # define the generare-and-test object for the given network
        self.gnt = None
        self.gnt = GnT(
            net=self.net.layers,
            hidden_activation=self.net.act_type,
            opt=self.opt,
            replacement_rate=replacement_rate,
            decay_rate=decay_rate,
            maturity_threshold=maturity_threshold,
            util_type=util_type,
            device=device,
            loss_func=self.loss_func,
            init=init,
            accumulate=accumulate,
        )
        
    def learn(self, x, target):
        """ 
        Learn using one step of gradient-descent and generate-&-test
        :param x: input
        :param target: desired output
        :return: loss
        """
        # do a forward pass and get the hidden activations
        output, features = self.net.predict(x)
        loss = self.loss_func(output, target)
        self.previous_features = features
        
        # do the backward pass and take a gradient step
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        
        # take a generate-and-test step
        self.opt.zero_grad()
        if isinstance(self.gnt, GnT):
            self.gnt.gen_and_test(features=self.previous_features)

        if self.loss_func == F.cross_entropy:
            return loss.detach(), output.detach()

        return loss.detach()



