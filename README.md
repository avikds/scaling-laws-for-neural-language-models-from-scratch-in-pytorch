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

## Results

```
Loading 'roneneldan/TinyStories' ('train' split) from Hugging Face. The first run requires an internet connection.

Loaded 3,522 stories (3,000,641 characters).
TinyStories as characters: 48 symbols; 2,382,861 training, 300,000 validation and 300,000 test characters. Loss is in nats per character (the paper: nats per BPE token).

[1] The ladder: 2-layer decoders, n_ctx = 32, d_ff = 4 d_model, d_attn = d_model   [20s]
    d_model   N = 12 n_layer d^2   exact non-embedding   embedding (V + n_ctx) d   6N FLOPs/token   d_model > n_ctx/12
          4                  384                   496                       320            2,304                True
          6                  864                 1,032                       480            5,184                True
          8                1,536                 1,760                       640            9,216                True
         12                3,456                 3,792                       960           20,736                True
         16                6,144                 6,592                     1,280           36,864                True
         24               13,824                14,496                     1,920           82,944                True
         32               24,576                25,472                     2,560          147,456                True
    the exact count adds 13 d biases and layer-norm weights per layer and 2 d for the final layer norm: 29% more than N at width 4, 4% at width 32
    our N spans 384 to 24,576 (the paper: 768 to 1.5 billion).

[2] L(N): every model trained for the same 1,500 steps of 32 x 32 = 1,024 tokens (1.54M tokens, read once: no repeats)   [20s]
    Adam, linear warmup for 75 steps then cosine decay to zero, peak LR = 4 x the paper's LR(N) = 0.003239 - 0.0001395 ln N
C:\Users\avikd\AppData\Roaming\Python\Python314\site-packages\triton\windows_utils.py:465: UserWarning: Failed to find CUDA. Install CUDA Toolkit (https://developer.nvidia.com/cuda-downloads) or set CUDA_HOME / CUDA_PATH environment variable.
  warnings.warn("Failed to find CUDA."
    d_model   4  N     384  lr 0.0096  test loss 2.444   (at step 713: 2.479, so 1.6% lower by the end)
    d_model   6  N     864  lr 0.0092  test loss 2.232   (at step 713: 2.285, so 2.3% lower by the end)
    d_model   8  N   1,536  lr 0.0089  test loss 2.122   (at step 713: 2.203, so 3.8% lower by the end)
    d_model  12  N   3,456  lr 0.0084  test loss 1.947   (at step 713: 2.071, so 6.1% lower by the end)
    d_model  16  N   6,144  lr 0.0081  test loss 1.748   (at step 713: 1.914, so 8.7% lower by the end)
    d_model  24  N  13,824  lr 0.0076  test loss 1.600   (at step 713: 1.748, so 8.6% lower by the end)
    d_model  32  N  24,576  lr 0.0073  test loss 1.522   (at step 713: 1.727, so 12.0% lower by the end)
    fit L(N) = (N_c / N)^alpha_N on all 7 models: alpha_N = 0.118, N_c = 8.3e+05, R^2 in log-log 0.9934   (paper: alpha_N = 0.076, N_c = 8.8e+13)
    the same fit without the two largest models (still improving fastest at the end): alpha_N = 0.116
    fit against the total count with embeddings: exponent 0.133, R^2 0.9941 (one depth only, so both counts give one smooth curve here)
    doubling N multiplies our loss by 2^-alpha_N = 0.922 (paper: 0.949)

[3] Compute: C = 6 N B S along every learning curve, and the best loss at each C   [74s]
    C  5.90e+07 FLOPs (6.8e-13 PF-days)   best loss 3.708   from N = 384
    C  1.25e+08 FLOPs (1.4e-12 PF-days)   best loss 3.174   from N = 384
    C  2.64e+08 FLOPs (3.1e-12 PF-days)   best loss 2.902   from N = 384
    C  5.60e+08 FLOPs (6.5e-12 PF-days)   best loss 2.651   from N = 384
    C  1.19e+09 FLOPs (1.4e-11 PF-days)   best loss 2.399   from N = 864
    C  2.51e+09 FLOPs (2.9e-11 PF-days)   best loss 2.328   from N = 864
    C  5.32e+09 FLOPs (6.2e-11 PF-days)   best loss 2.251   from N = 1,536
    C  1.13e+10 FLOPs (1.3e-10 PF-days)   best loss 2.123   from N = 3,456
    C  2.39e+10 FLOPs (2.8e-10 PF-days)   best loss 1.956   from N = 6,144
    C  5.05e+10 FLOPs (5.8e-10 PF-days)   best loss 1.763   from N = 6,144
    C  1.07e+11 FLOPs (1.2e-09 PF-days)   best loss 1.623   from N = 13,824
    C  2.26e+11 FLOPs (2.6e-09 PF-days)   best loss 1.521   from N = 24,576
    fit L(C) = (C_c / C)^alpha_C: alpha_C = 0.099 (paper, fixed batch: 0.057); the best N grows as C^0.54 (paper, adjusted compute: N_opt ~ C^0.73)
    sample efficiency: tokens each model needs to reach a test loss (- = not reached)
    N          L = 2.5      L = 2.3      L = 2.1      L = 1.9      L = 1.7
        384       6.37e+05            -            -            -            -
        864       1.59e+05     6.33e+05            -            -            -
      1,536       1.73e+05     4.47e+05            -            -            -
      3,456       1.42e+05     2.58e+05     6.19e+05            -            -
      6,144       1.01e+05     2.01e+05     4.20e+05     7.63e+05            -
     13,824       7.60e+04     1.48e+05     2.78e+05     4.87e+05     8.78e+05
     24,576       9.21e+04     1.56e+05     3.00e+05     4.84e+05     7.85e+05

[4] L(N, D): train on the first D training characters, repeated, stop when validation loss stops falling   [74s]
    eval every 25 steps on 16k validation characters, patience 4, same schedule and step cap; no dropout
    N  1,536  D   8,000  ( 57.6 epochs at the best step  450, ran  550)   test loss 2.267   vs 2.122 with unlimited data
    N  1,536  D  32,000  ( 48.0 epochs at the best step 1500, ran 1500)   test loss 2.179   vs 2.122 with unlimited data
    N  1,536  D 128,000  ( 12.0 epochs at the best step 1500, ran 1500)   test loss 2.083   vs 2.122 with unlimited data
    N  6,144  D   8,000  ( 60.8 epochs at the best step  475, ran  575)   test loss 2.175   vs 1.748 with unlimited data
    N  6,144  D  32,000  ( 45.6 epochs at the best step 1425, ran 1500)   test loss 1.920   vs 1.748 with unlimited data
    N  6,144  D 128,000  ( 12.0 epochs at the best step 1500, ran 1500)   test loss 1.775   vs 1.748 with unlimited data
    N 24,576  D   8,000  ( 44.8 epochs at the best step  350, ran  450)   test loss 2.147   vs 1.522 with unlimited data
    N 24,576  D  32,000  ( 35.2 epochs at the best step 1100, ran 1200)   test loss 1.829   vs 1.522 with unlimited data
    N 24,576  D 128,000  ( 12.0 epochs at the best step 1500, ran 1500)   test loss 1.515   vs 1.522 with unlimited data
    L(D) for the largest model (N = 24,576): alpha_D = 0.126, D_c = 3.6e+06 characters (paper, a 36-layer model of 1280 wide: alpha_D = 0.095, D_c = 5.4e+13 tokens)
    fit of L(N, D) = [(N_c/N)^(alpha_N/alpha_D) + D_c/D]^alpha_D on 9 early-stopped runs and 7 unlimited-data runs: alpha_N = 0.121, alpha_D = 0.153, N_c = 6.6e+05, D_c = 9.7e+05
    (paper: alpha_N = 0.076, alpha_D = 0.103, N_c = 6.4e+13, D_c = 1.8e+13)
    overfitting delta L = L(N, D) / L(N, inf) - 1 against the combination N^(alpha_N/alpha_D) / D:
      N  1,536  D 128,000   N^0.79/D =   0.00263   measured -0.018   formula  0.009
      N  6,144  D 128,000   N^0.79/D =    0.0079   measured  0.016   formula  0.026
      N  1,536  D  32,000   N^0.79/D =    0.0105   measured  0.027   formula  0.034
      N 24,576  D 128,000   N^0.79/D =    0.0237   measured -0.005   formula  0.070
      N  6,144  D  32,000   N^0.79/D =    0.0316   measured  0.099   formula  0.089
      N  1,536  D   8,000   N^0.79/D =    0.0421   measured  0.068   formula  0.111
      N 24,576  D  32,000   N^0.79/D =     0.095   measured  0.202   formula  0.196
      N  6,144  D   8,000   N^0.79/D =     0.126   measured  0.244   formula  0.235
      N 24,576  D   8,000   N^0.79/D =      0.38   measured  0.411   formula  0.420
    data for less than a 2% penalty: D > 170 N^0.79 (paper: D > 5e3 N^0.74); 8x the parameters needs 5.2x the data (paper: about 5x)

[5] Critical batch size: steps S and tokens E to reach a loss at different batch sizes (d_model 12)   [136s]
    batch   4 x 32 =   128 tokens:  L 2.6: S   280, E   35,840   L 2.45: S   360, E   46,080   L 2.3: S   720, E   92,160
    batch   8 x 32 =   256 tokens:  L 2.6: S   168, E   43,008   L 2.45: S   224, E   57,344   L 2.3: S   448, E  114,688
    batch  16 x 32 =   512 tokens:  L 2.6: S   140, E   71,680   L 2.45: S   180, E   92,160   L 2.3: S   340, E  174,080
    batch  32 x 32 = 1,024 tokens:  L 2.6: S   126, E  129,024   L 2.45: S   168, E  172,032   L 2.3: S   266, E  272,384
    batch  64 x 32 = 2,048 tokens:  L 2.6: S   100, E  204,800   L 2.45: S   130, E  266,240   L 2.3: S   200, E  409,600
    L 2.6: S_min   93.8  E_min    22,363  B_crit = E_min / S_min =    239 tokens
    L 2.45: S_min  123.0  E_min    29,083  B_crit = E_min / S_min =    237 tokens
    L 2.3: S_min  179.2  E_min    71,283  B_crit = E_min / S_min =    398 tokens
    fit B_crit(L) = B_* / L^(1/alpha_B): alpha_B = 0.237, B_* = 1.23e+04 tokens (paper: alpha_B = 0.21, B_* = 2e8 tokens; B_crit doubles every 15% fall in loss, paper 13%)
    C_min = C / (1 + B / B_crit(L)) on the ladder's curves (B = 1,024 tokens): alpha_C_min = 0.077 (paper 0.05), best N ~ C_min^0.39 (paper 0.73)
    our B_crit was measured between losses 2.3 and 2.6; the ladder reaches 1.52, so below the measured range B_crit(L) is extrapolated

[6] Exponents, ours (characters, N from 384 to 24,576, CPU) and the paper's (BPE, N up to 1.5e9)   [142s]
    alpha_N  from L(N)         ours  0.118   paper 0.076
    alpha_N  from L(N, D)      ours  0.121   paper 0.076
    alpha_D  from L(D)         ours  0.126   paper 0.095
    alpha_D  from L(N, D)      ours  0.153   paper 0.103
    alpha_C  fixed batch       ours  0.099   paper 0.057
    alpha_C_min                ours  0.077   paper 0.05
    alpha_B                    ours  0.237   paper 0.21
    N_opt exponent (C_min)     ours  0.387   paper 0.73
    Settings changed from the paper: characters (56 symbols) instead of BPE tokens (50,257); TinyStories instead of
    WebText2; n_ctx 32 instead of 1,024; B = 1,024 tokens instead of 2^19; 1,500 steps with 75 of warmup instead of
    250,000 with 3,000; peak learning rate 4 x LR(N) for these short runs; no dropout in the limited-data runs (the
    paper uses 10%); early stopping on a validation set with the test loss reported; B_crit measured on one model size;
    every model has 2 layers and width 4 to 32. Our models are 5 to 8 orders of magnitude smaller than the paper's and
    the larger ones are not trained to convergence, so the exponents compare the method, not the paper's values.

total time 142s
```
