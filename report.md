---
output: github_document
title: report.md
---

# Self-Pruning Neural Network

## Overview

This project implements a self-pruning neural network where each weight
is associated with a learnable gate. These gates determine whether a
connection should be active or pruned during training. The objective is
to reduce model complexity while maintaining performance by removing
redundant weights.

------------------------------------------------------------------------

## 1. Why L1 Regularization Encourages Sparsity

Each weight in the network is multiplied by a sigmoid-based gate value,
which lies between 0 and 1. These gates are controlled by learnable
parameters (`gate_scores`).

To encourage pruning, an L1-style regularization penalty is applied to
the gate values. L1 regularization penalizes the magnitude of parameters
and produces a constant gradient that pushes values toward zero. Unlike
L2 regularization, which mainly reduces magnitude, L1 actively
encourages parameters to become exactly zero.

As a result, many gate values shrink toward zero, effectively disabling
their corresponding weights and producing a sparse neural network.

------------------------------------------------------------------------

## 2. Experimental Results

  Lambda (λ)   Test Accuracy   Sparsity Level (%)
  ------------ --------------- --------------------
  0.01         51.49%          40.27%
  0.1          51.95%          40.75%
  1.0          51.32%          44.64%
  10.0         49.46%          65.80%

### Observation

As the value of λ increases, the sparsity level of the model increases,
indicating that more weights are pruned. At the same time, the model
maintains relatively stable accuracy with only a slight decrease.

This suggests that many of the pruned connections were redundant and not
critical for the classification task. Therefore, the model achieves
significant compression without a major loss in performance,
demonstrating an effective trade-off between model complexity and
accuracy.

------------------------------------------------------------------------

## 3. Gate Value Distribution

![Gate Value Distribution](gate_distribution.png)

The histogram above shows the distribution of gate values after
training. A large concentration of values is observed near zero,
indicating that many weights have been effectively pruned.

At the same time, a smaller set of gate values remains above zero,
representing important connections retained by the model.

This distribution confirms that the pruning mechanism successfully
distinguishes between important and redundant weights, resulting in an
efficient sparse neural network.

------------------------------------------------------------------------

## Conclusion

This project demonstrates how learnable gating mechanisms combined with
L1 regularization can effectively prune neural network weights. The
results show that significant sparsity can be achieved while maintaining
reasonable accuracy, highlighting the potential of self-pruning networks
for model compression and efficiency.
