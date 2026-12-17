# Multi-layer Perceptron (PyTorch)

Self-exploration of the Multi-layer Perceptron as a foundational project; showcasing my understanding of pre-requisites for modern deep learning architectures

## What This Code Explores

* **Architecture (`nn.Sequential`):** Alternating `nn.Linear` and `nn.ReLU` layers (`in_feat` -> `out_feat` -> `in_feat`) for non-linear feature transformation and reconstruction.
* **Loss Computation (`nn.BCELoss`):** Measuring prediction error against target tensors over multiple epochs.
* **Gradients (`torch.autograd`):** Directly inspecting `autograd.backward` and `autograd.grad` instead of relying solely on standard high-level shortcuts.
* **Optimizer Mechanics (`torch.optim`):** Understanding how an optimizer connects to tensors and updates weights during a training loop.

## Status
Work-in-progress prototype focused on mapping out the core tensor-to-gradient pipeline.
