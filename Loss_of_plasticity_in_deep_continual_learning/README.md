# Loss of plasticity in deep continual learning

- Paper Link: [Loss of plasticity in deep continual learning](https://www.nature.com/articles/s41586-024-07711-7)

> 简单来说，该研究使用经典的ImageNet数据集、神经网络和学习算法的各种变体来展示可塑性的丧失。只有通过不断向网络注入多样性的算法才能无限期地维持可塑性。基于这思路，该研究还提出了<持续方向传播算法>，这是方向传播的一种变体，其中一小部分较少使用的单元被持续随机地重新初始化。实验结果表明，基于梯度下降的方法是不够的，持续的深度学习需要随机的、非梯度的成分来保持可变性和可塑性。

## 1- Abstract

1. Despite its successes, deep learning has difficulty adapting to changing data.
   1. in almost all applications, deep learning is restricted to a special training phase and turned off when the network is actually used.
2. The common strategy for incorporating substantial new data has been simply to discard the old network and train a new one from scratch on the old and new data.
   1. LLM may cost millions of dollars 
   2. a wide range of real-world applications require adapting ti change.
3. research method:
   1. data:  ImageNet
   2. train: split n pair 2 classification task; train step by step
   3. evaluation: accuarcy of early trained data 
4. new algorithm: continue backpropagation 
   1. like classical backpropagation
   2. a tiny proportion of less-used units are reinitialized on each step
   3. inspired by a long history of methods for automatically generating and test features


## 2- Plasticity loss in supervised learning 

1. **sequence task** ImageNet: for a well-tuned network, performance first improves and then falls substantially, ending near or below the linear baseline
   1. The Shrink and Perturb algorithm: L2 & data processing
2. **incremental training** CIFAR-100: used an 18-layer residual network with a variable number of heads, adding heads as new classes were added.(Like MoE ?)
   1. Example: the network that was trained first on five classes, and then on all ten classes, is compared with a network retrained from scratch on all ten classes.
      1. Better: benifit
      2. Worse: genuine loss of plasticity
      3. incremental training was initially better than retraining, but after 40 classes, the incrementally trained network showed loss of plasticity that became increasingly severe


## 3- Plasticity loss in reinforcement learning

> Not only can the evironment change but the behaviour of the learning agent can also change, thereby influencing the data it receives even if the environment is stationary.
> For this reason, the need for continual learning is often more apparent in reinforcement learning

1. About RL Data And policy-model: The learning ability of an algorithm is thus confounded with its ability to generate informative data. -> rl result tend to be more stochastic and more widely varying than in supervised learning.
2. simulated ant-like robot tasked with moving forwards:
   1. series of episodes, steps <= 1000
   2. Result Ana:
      1. the avgerage performance of PPO increased for about 3 million steps but then collapsed After 20 million steps, the ant is failing every episode and is unable to learn to move forwards efficiently.
      2. Add L2: preventing continual growth of weights but also resulted in very small weight, which prevented the agent from committing to good behaviour.
      3. The addition of continual backpropagation (with slight L2) performed better overall.


## 4- Maintaining plasticity

1. popular methods such as Adam, Dropout and normalization actually increased loss of plasticity
2. L2 -> The small weights allow the network to remain plastic.
3. Shrink and Perturb is L2 regularization plus small random changes in weights at each step.
4. non-growing wieghts and sustained variability in the network may be important for maintaining plasticity.
5. continual backpropagation: fully overcame loss of plasticity, with a high stable rank and almost no dead units throughout learning

||Conventional backpropagation|continual backpropagation|
|-|-|-|
|before training| initialization with small random weights| initialization with small random weights |
|Training| gradient descent at each training step |<font color=darkred>reinitializes a small number of units (least-used) during training</font>,typically fewer than one per step |
|Desc| initialization provides  varibility, with continued training varibility tends to be lost | fully overcame loss of plasticity |


> Our results are consistent with the idea that 
>     1- **small weights reduce losses of plasticity**
>     2- **continual injection of variability further mitigates loss of plasticity**
>     3- **selectively adds variability**
>     4- **trial-and-error processes in evolution and behaviour: a form of variation and selection in the space of neuron-like units, combined with continuing gradient descent**
>     5- **it is just one variation of this idea**
>

## 5- Discussion

1. during training, many of the networks’ neuron-like units become dormant, overcommitted and similar to each other, hampering the ability of the networks to learn new things
2. Plasticity loss is often severe when learning continues for many tasks, but may not occur at all for small numbers of tasks.
3. The problem of plasticity loss is not intrinsic to deep learning


## Method 

- contribution utility: product of units' activation and outgoing weight
  - $u_l[i]=\eta \times u_l[i] + (1-\eta) \times |h_{l,i,t}|\times \sum_{k=1}^{n_{l+1}}|W{l,i,k,t}|$
  - $\eta = 0.99$
  - $u_l[i]$: 第 l 层第 i 个隐藏单元在时间 t 的贡献效用
  - $h_{l,i,t}$: 时间 t 时第 l 层第 i 个隐藏单元的输出
  - $W{l,i,k,t}$: 代表其权重; $n_{l+1}$: 第 l+1 层的单元数量
  - 当一个隐藏单元被重新初始化时，它的输出的权重将被初始化为零。这么做是为了新添加的隐藏单元不会影响模型已经学到的功能。但是这样也容易导致新的隐藏单元很快被重新初始化。
