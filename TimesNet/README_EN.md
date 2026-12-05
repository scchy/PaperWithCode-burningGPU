# TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis

[中文](./README.md) | English

- Paper Link: [ICLR 2023](https://openreview.net/pdf?id=ju_Uqw384Oq)
- GithubCode: [https://github.com/thuml/Time-Series-Library/blob/main/models/TimesNet.py](https://github.com/thuml/Time-Series-Library/blob/main/models/TimesNet.py)

## 1- Summary

Previous methods:
- attempt to model temporal variations directly from the 1D time series (extremely challenging).

TimesNet:
- models the complex temporal variations of multi-periodicity — intraperiod- and
  interperiod-variations.
- extends 1D -> 2D, based on multiple periods.
  - TimesBlock as a task-general backbone for time series analysis.

SOTA on five mainstream time series tasks:
- short- and long-term forecasting
- imputation
- classification
- anomaly detection

## 2- Introduction

Analysis:
- 1st. Real-world time series usually exhibit multi-periodicity, e.g. daily and yearly
  variations in weather observations, weekly and quarterly variations in electricity
  consumption.
- 2ed. The variation of each time point is not only influenced by its adjacent area
  (intraperiod-variation) but also strongly related to the variation of adjacent periods
  (interperiod-variation).
- For series without clear periodicity, the variation is dominated by
  intraperiod-variation and is equivalent to the infinite-period case.

Contributions:
- 1st. Motivated by multi-periodicity and the complex interactions within and between
  periods, we find a modular way for temporal variation modeling.
- 2ed. We propose TimesNet with TimesBlocks to discover multiple periods and capture
  temporal 2D-variations from the transformed 2D tensors with a parameter-efficient
  inception block.
- 3rd. TimesNet achieves consistent SOTA on five mainstream time series analysis tasks,
  with detailed and insightful visualizations.

## 3- TimesNet

### 3.1 Transform 1D-variations into 2D-variations

![1Dto2D](./pic/TimesNet-1Dto2D.png)

Each time point involves <font color=darkred>two types of temporal variations — with its
adjacent area, and with the same phase across different periods — namely intraperiod- and
interperiod-variations</font>.

The original 1D structure can only represent variations between adjacent time points.
To overcome this, we explore a two-dimensional structure of temporal variations, which
explicitly captures variations within and between periods, offering stronger
representation capability and benefiting downstream representation learning.

$X_{1D} \in \mathcal{R}^{T \times C}$ — first discover the periods. We analyze the time
series in the frequency domain via FFT.

$$\bf{A} = Avg(Amp(FFT(X_{1D}))), \{f_1, f_2, ..., f_k\}=\underset{f_* \in \{1, ..., \lceil \frac{T}{2}\rceil\}}{arg\ Topk} (A), p_i = \lceil \frac{T}{f_i}\rceil, i \in \{1, .., k\} \ \ \ (1)$$

Equation 1 summarized:
$$A, \{f_1, ..., f_k\}, \{p_1, ..., p_k\}=Period(X_{1D}) \ \ \ (2)$$
- $f_i$: frequency
- $p_i = \lceil \frac{T}{f_i}\rceil$: period length

Reshape the 1D series $X_{1D} \in \mathcal{R}^{T \times C}$ into multiple 2D tensors:
$$X^{i}_{2D} = Reshape_{p_i, f_i}(Padding(X_{1D})), i \in \{1, ..., k\}$$

- $Padding(\cdot)$ pads zeros along the temporal dimension to make the series compatible
  with $Reshape_{p_i, f_i}(\cdot)$
  - rows: $p_i$
  - columns: $f_i$
- $X^{i}_{2D} \in \mathcal{R}^{T\times C}$ is the i-th reshaped series based on frequency-$f_i$
- we obtain a set of 2D tensors $\{ X^{1}_{2D}, ..., X^{k}_{2D} \}$

This transformation also introduces two types of localities into the 2D tensors:
locality among adjacent time points (columns, intraperiod-variation) and among adjacent
periods (rows, interperiod-variation). Thus temporal 2D-variations can be easily captured
by 2D kernels.

### 3.2 TimesBlock

TimesBlocks are organized in a residual way.
![timeBlock](./pic/TimesNet-TimeBlock.png)

$X_{1D}^0 = Embed(X_{1D}),\ \ X_{1D}^0 \in \mathcal{R}^{T\times d_{model}}$ -->
$X^{l}_{1D} = TimesBlock(X^{l-1}_{1D}) + X^{l-1}_{1D}, \ \ X^{l}_{1D} \in \mathcal{R}^{T\times d_{model}}$

The whole process has two successive parts:

1. Capturing temporal 2D-variations
   1. As in Equation 1, transform the 1D series into 2D space and obtain a set of
      2D tensors
    - $A^{l-1},\{f_1,...,f_k\},\{p_1, ..., p_k\}=Period(X^{l-1}_{1D})$
    - $X_{2D}^{l, i}=Reshape_{p_i, f_i}(Padding(X^{l-1}_{1D})), i\in \{1, ..., k\}$
    - $\hat{X}_{2D}^{l, i}=Inception(X^{l, i}_{2D}), i\in \{1, ..., k\}$
    - $\hat{X}_{1D}^{l, i}=Trunc(Reshape_{1, p_i\times f_i}(\hat{X}_{2D}^{l, i})), i\in \{1, ..., k\}$
        - $X_{2D}^{l, i} \in \mathcal{R}^{p_i \times f_i \times d_{model}}$
        - the 2D kernel

2. Adaptively aggregating representations
    - fuse the k different 1D-representations $\{\hat{X}_{1D}^{l, 1}, ..., \hat{X}_{1D}^{l, k}\}$ for the next layer
    - Inspired by Auto-Correlation (2021), **the amplitudes A reflect the relative
      importance of the selected frequencies and periods.**
        - $\hat{A}_{f_1}^{l-1}, ..., \hat{A}_{f_k}^{l-1}=Softmax(A_{f_1}^{l-1}, ..., A_{f_k}^{l-1})$
        - $X_{1D}^l = \sum_{i=1}^{k}\hat{A}_{f_i}^{l-1} \times \hat{X}_{1D}^{l, i}$

3. Generality across 2D vision backbones
    - 2D backbones for representation learning bring better performance.
    - The main experiments use the parameter-efficient inception block, as shown in
      Equation 5 (Inception).

## 4- Experiments

1. SHORT- AND LONG-TERM FORECASTING
    - TimesNet performs well in both long-term and short-term settings; concretely, it
      achieves state-of-the-art in more than 80% of cases in long-term forecasting.

## 5- Conclusion and Future Work

This paper presents TimesNet as a task-general foundation model for time series analysis.
Motivated by multi-periodicity, TimesNet unravels intricate temporal variations with a
modular architecture and captures intraperiod- and interperiod-variations in 2D space via
a parameter-efficient inception block.

Future Work:
- explore large-scale pre-training methods on time series
    - TimesNet as a backbone can generally benefit various downstream tasks.
