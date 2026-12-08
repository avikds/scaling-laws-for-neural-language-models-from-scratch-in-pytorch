# Scaling Laws for Neural Language Models from Scratch in PyTorch

Scaling Laws for Neural Language Models (Kaplan et al., 2020), rebuilt in PyTorch at CPU scale on TinyStories read as characters. Count a Transformer's parameters and training compute the way the paper does: N, the parameters outside the embeddings, and C = 6NBS floating point operations. Write a small decoder-only Transformer, the paper's learning-rate rule LR(N) with warmup and cosine decay, a training loop that records the loss against tokens and compute, and early stopping on a validation set. Then train a ladder of seven models whose N spans almost two orders of magnitude and fit the paper's laws to what they do: the power law L(N), the best loss at each compute budget and the model size that reaches it, how many tokens each model needs to reach a loss, L(D) and the overfitting formula L(N, D) from runs on smaller datasets, and the critical batch size from runs at several batch sizes, which turns compute C into the adjusted C_min. Every fitted exponent is printed next to the paper's, with the gap between tiny character models and the paper's range stated plainly.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** count_params
- [x] **2.** Block
- [x] **3.** DecoderLM
- [x] **4.** lm_loss
- [x] **5.** evaluate
- [x] **6.** lr_schedule
- [x] **7.** train_lm
- [x] **8.** train_early_stopped
- [x] **9.** fit_power_law
- [x] **10.** fit_L_ND
- [x] **11.** compute_frontier
- [x] **12.** tokens_to_reach
- [x] **13.** fit_critical_batch

---

Built on Deep-ML.
