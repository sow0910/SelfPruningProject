# Self-Pruning Neural Network

## Overview

This project implements a **Self-Pruning Neural Network** that learns to remove unnecessary weights during training using a gating mechanism and L1-based sparsity regularization.

Each weight in the network is associated with a learnable gate. These gates determine whether a connection should be active or pruned, enabling the model to **reduce complexity while maintaining performance**.

---

## Key Features

* PrunableLinear layer with learnable sigmoid-based gates
* L1-inspired regularization to enforce sparsity
* Automatic weight pruning during training
* Analysis of **accuracy vs sparsity trade-off**
* Visualization of gate value distribution

---

## Architecture

The model is a simple feedforward neural network:

* Input Layer: Flattened CIFAR-10 images (32 × 32 × 3)
* Hidden Layer 1: 256 neurons (PrunableLinear)
* Hidden Layer 2: 128 neurons (PrunableLinear)
* Output Layer: 10 classes

Each layer uses:

* Learnable weights
* Learnable gate scores
* Sigmoid activation to produce gate values

---

## How It Works

Each weight is modified as:

```
effective_weight = weight × sigmoid(gate_score)
```

* If gate ≈ 1 → connection is active
* If gate ≈ 0 → connection is pruned

To encourage pruning, a sparsity loss is added:

```
Loss = Classification Loss + λ × Sparsity Loss
```

Where:

* Sparsity Loss = sum of gate values
* λ controls pruning strength

---

## Experimental Results

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
| ---------- | ------------- | ------------------ |
| 0.01       | 51.49%        | 40.27%             |
| 0.1        | 51.95%        | 40.75%             |
| 1.0        | 51.32%        | 44.64%             |
| 10.0       | 49.46%        | 65.80%             |

### Observations

* Increasing λ increases sparsity
* Accuracy remains relatively stable
* Indicates many weights are redundant
* Demonstrates effective model compression

---

## Gate Value Distribution

![Gate Value Distribution](gate_distribution.png)

The distribution shows:

* A large spike near 0 → pruned weights
* Remaining values above 0 → important connections

This confirms successful separation of useful and redundant weights.

---

## Project Structure

```
SelfPruningProject/
│
├── self_pruning_nn.py      # Main implementation
├── report.md               # Case study report
├── gate_distribution.png   # Visualization
└── README.md               # Project documentation
```

---

## How to Run

### 1. Install dependencies

```
pip install torch torchvision matplotlib
```

---

### 2. Run the script

```
python self_pruning_nn.py
```

---

### 3. Output

* Training logs
* Accuracy and sparsity results
* Gate distribution plot

---

## Key Learnings

* L1 regularization encourages sparsity by pushing values toward zero
* Neural networks contain many redundant parameters
* Significant compression is possible without large accuracy loss
* Trade-off exists between model complexity and performance

---

## Conclusion

This project demonstrates how learnable gating mechanisms combined with sparsity regularization can effectively prune neural networks. The approach enables efficient model compression while preserving performance, making it useful for resource-constrained environments.

---




