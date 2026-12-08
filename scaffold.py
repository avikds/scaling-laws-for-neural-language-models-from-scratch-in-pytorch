"""
Scaling Laws for Neural Language Models from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Scaling Laws for Neural Language Models from Scratch in PyTorch (Kaplan et al., 2020).

Story: count N and C the way the paper does; train a ladder of seven 2-layer decoders, N from 384 to
24,576, for the same number of steps on text that is never repeated, and fit L(N); read the best
loss at each compute budget C = 6NBS off their learning curves, with the model size that reaches it,
and how many tokens each size needs to reach a loss; early-stop three of the sizes on 8k to 128k
characters and fit L(D) and the overfitting law L(N, D); measure the critical batch size from runs
at five batch sizes and use it to turn C into C_min. The paper fits models up to 1.5 billion
parameters on BPE tokens over 250,000 steps on GPUs; ours are tiny character models trained for
1,500 steps on one CPU, so every exponent is printed next to the paper's as a comparison of method,
not a reproduction of its numbers.
"""
import copy
import math
import time
import numpy as np
import torch


def load_corpus(n_valid=300_000, n_test=300_000):
    """TinyStories as one stream of character ids: returns (train, valid, test, vocab).

    The stories are lower-cased, curly quotes and dashes are replaced by plain ASCII, other non-ASCII symbols are
    dropped, runs of white space become one space, and the stories are joined by a newline. vocab is the sorted
    string of the characters that occur, and every character is replaced by its index in vocab. The last n_test
    characters are the test set, the n_valid before them the validation set, and everything before that the
    training stream. All three are 1-D int64 tensors."""
    import dml_data
    swap = {"’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "—": "-", "–": "-"}
    stories = []
    for story in dml_data.load("tinystories").stories:
        text = story.lower()
        for a, b in swap.items():
            text = text.replace(a, b)
        stories.append(" ".join(text.encode("ascii", "ignore").decode().split()))
    text = "\n".join(stories)
    vocab = "".join(sorted(set(text)))
    lookup = np.zeros(128, dtype=np.int64)
    lookup[[ord(c) for c in vocab]] = np.arange(len(vocab))
    ids = torch.from_numpy(lookup[np.frombuffer(text.encode("ascii"), dtype=np.uint8)])
    n = len(ids)
    return ids[:n - n_valid - n_test], ids[n - n_valid - n_test:n - n_test], ids[n - n_test:], vocab


PAPER = {"alpha_N": 0.076, "N_c": 8.8e13, "alpha_D": 0.095, "D_c": 5.4e13, "alpha_C": 0.057, "alpha_C_min": 0.050,
         "alpha_B": 0.21, "p_N": 0.73, "table2": (0.076, 0.103, 6.4e13, 1.8e13)}
WIDTHS = [4, 6, 8, 12, 16, 24, 32]
N_LAYER, N_CTX, BATCH, STEPS = 2, 32, 32, 1500
LR_SCALE = 4.0


def make_model(n_vocab, d_model, dropout=0.0, seed=0):
    torch.manual_seed(seed)
    return DecoderLM(n_vocab, N_CTX, N_LAYER, d_model, max(1, d_model // 8), dropout)


def r2(x, y, alpha, x_c):
    ly = np.log(y)
    pred = alpha * (math.log(x_c) - np.log(x))
    return 1 - float(((ly - pred) ** 2).sum() / ((ly - ly.mean()) ** 2).sum())


def section(title, t0):
    print(f"\n{title}   [{time.time() - t0:.0f}s]")


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    train, valid, test, vocab = load_corpus()
    V, B = len(vocab), BATCH * N_CTX
    print(f"TinyStories as characters: {len(vocab)} symbols; {len(train):,} training, {len(valid):,} validation and"
          f" {len(test):,} test characters. Loss is in nats per character (the paper: nats per BPE token).")

    # ---- 1. The ladder and its parameter counts ----
    section("[1] The ladder: 2-layer decoders, n_ctx = 32, d_ff = 4 d_model, d_attn = d_model", t0)
    print("    d_model   N = 12 n_layer d^2   exact non-embedding   embedding (V + n_ctx) d   6N FLOPs/token   d_model > n_ctx/12")
    for d in WIDTHS:
        c = count_params(N_LAYER, d, N_CTX, V)
        m = make_model(V, d)
        print(f"    {d:7d}   {c['N']:18,d}   {m.non_embedding_count():19,d}   {c['embedding']:23,d}   {c['train_flops']:14,d}"
              f"   {str(d > N_CTX / 12):>17}")
    print("    the exact count adds 13 d biases and layer-norm weights per layer and 2 d for the final layer norm: 29% more"
          " than N at width 4, 4% at width 32")
    print(f"    our N spans {count_params(N_LAYER, WIDTHS[0], N_CTX, V)['N']:,} to {count_params(N_LAYER, WIDTHS[-1], N_CTX, V)['N']:,}"
          " (the paper: 768 to 1.5 billion).")

    # ---- 2. L(N) ----
    marks = sorted({int(round(s)) for s in np.geomspace(25, STEPS, 12)})
    section(f"[2] L(N): every model trained for the same {STEPS:,} steps of {BATCH} x {N_CTX} = {B:,} tokens"
            f" ({STEPS * B / 1e6:.2f}M tokens, read once: no repeats)", t0)
    print(f"    Adam, linear warmup for {STEPS // 20} steps then cosine decay to zero, peak LR = {LR_SCALE:g} x the paper's"
          " LR(N) = 0.003239 - 0.0001395 ln N")
    curves, final = {}, {}
    for d in WIDTHS:
        m = make_model(V, d)
        lr = LR_SCALE * paper_lr(m.N)
        curve = train_lm(m, train, STEPS, BATCH, lr, eval_data=test, eval_at=marks)
        curves[m.N] = curve
        final[m.N] = evaluate(m, test, n_batches=16)
        late = curve[-3]["loss"]
        print(f"    d_model {d:3d}  N {m.N:7,d}  lr {lr:.4f}  test loss {final[m.N]:.3f}   (at step {curve[-3]['step']}:"
              f" {late:.3f}, so {100 * (late - curve[-1]['loss']) / late:.1f}% lower by the end)")
    Ns = np.array(sorted(final), dtype=float)
    Ls = np.array([final[n] for n in sorted(final)])
    aN, Nc = fit_power_law(Ns, Ls)
    print(f"    fit L(N) = (N_c / N)^alpha_N on all {len(Ns)} models: alpha_N = {aN:.3f}, N_c = {Nc:.2g},"
          f" R^2 in log-log {r2(Ns, Ls, aN, Nc):.4f}   (paper: alpha_N = {PAPER['alpha_N']}, N_c = {PAPER['N_c']:.1e})")
    aN5, Nc5 = fit_power_law(Ns[:5], Ls[:5])
    print(f"    the same fit without the two largest models (still improving fastest at the end): alpha_N = {aN5:.3f}")
    tot = np.array([n + (V + N_CTX) * d for n, d in zip(Ns, WIDTHS)])
    aT, Tc = fit_power_law(tot, Ls)
    print(f"    fit against the total count with embeddings: exponent {aT:.3f}, R^2 {r2(tot, Ls, aT, Tc):.4f}"
          " (one depth only, so both counts give one smooth curve here)")
    print(f"    doubling N multiplies our loss by 2^-alpha_N = {2 ** -aN:.3f} (paper: {2 ** -PAPER['alpha_N']:.3f})")

    # ---- 3. Compute frontier (fixed batch) and sample efficiency ----
    section("[3] Compute: C = 6 N B S along every learning curve, and the best loss at each C", t0)
    frontier = compute_frontier({n: [(p["compute"], p["loss"]) for p in c] for n, c in curves.items()}, n_points=12)
    for C, L, n in frontier:
        print(f"    C {C:9.2e} FLOPs ({C / 8.64e19:.1e} PF-days)   best loss {L:.3f}   from N = {n:,}")
    aC, Cc = fit_power_law([f[0] for f in frontier], [f[1] for f in frontier])
    slope_N = float(np.polyfit(np.log([f[0] for f in frontier]), np.log([f[2] for f in frontier]), 1)[0])
    print(f"    fit L(C) = (C_c / C)^alpha_C: alpha_C = {aC:.3f} (paper, fixed batch: {PAPER['alpha_C']});"
          f" the best N grows as C^{slope_N:.2f} (paper, adjusted compute: N_opt ~ C^{PAPER['p_N']})")
    print("    sample efficiency: tokens each model needs to reach a test loss (- = not reached)")
    targets = [2.5, 2.3, 2.1, 1.9, 1.7]
    print("    N        " + "".join(f"  L = {t:<7}" for t in targets))
    for n, c in curves.items():
        row = [tokens_to_reach([(p["tokens"], p["loss"]) for p in c], t) for t in targets]
        print(f"    {n:7,d}  " + "".join(f"  {('%.2e' % r) if r else '-':>11}" for r in row))

    # ---- 4. L(D) and L(N, D) with early stopping ----
    section("[4] L(N, D): train on the first D training characters, repeated, stop when validation loss stops falling", t0)
    print("    eval every 25 steps on 16k validation characters, patience 4, same schedule and step cap; no dropout")
    grid = []
    for d in (8, 16, 32):
        for D in (8_000, 32_000, 128_000):
            m = make_model(V, d)
            res = train_early_stopped(m, train[:D], valid, STEPS, BATCH, LR_SCALE * paper_lr(m.N))
            L = evaluate(m, test, n_batches=16)
            grid.append((m.N, D, L))
            print(f"    N {m.N:6,d}  D {D:7,d}  ({res['stop_step'] * B / D:5.1f} epochs at the best step {res['stop_step']:4d},"
                  f" ran {res['steps_run']:4d})   test loss {L:.3f}   vs {final[m.N]:.3f} with unlimited data")
    big = count_params(N_LAYER, 32, N_CTX, V)["N"]
    Dl = [D for n, D, L in grid if n == big]
    aD, Dc = fit_power_law(Dl, [L for n, D, L in grid if n == big])
    print(f"    L(D) for the largest model (N = {big:,}): alpha_D = {aD:.3f}, D_c = {Dc:.2g} characters"
          f" (paper, a 36-layer model of 1280 wide: alpha_D = {PAPER['alpha_D']}, D_c = {PAPER['D_c']:.1e} tokens)")
    pts = grid + [(n, math.inf, final[n]) for n in final]
    p = fit_L_ND([q[0] for q in pts], [q[1] for q in pts], [q[2] for q in pts], init=(aN, aD, Nc, Dc))
    a_N, a_D, N_c, D_c = p["alpha_N"], p["alpha_D"], p["N_c"], p["D_c"]
    print(f"    fit of L(N, D) = [(N_c/N)^(alpha_N/alpha_D) + D_c/D]^alpha_D on {len(grid)} early-stopped runs and {len(final)}"
          f" unlimited-data runs: alpha_N = {a_N:.3f}, alpha_D = {a_D:.3f}, N_c = {N_c:.2g}, D_c = {D_c:.2g}")
    t2 = PAPER["table2"]
    print(f"    (paper: alpha_N = {t2[0]}, alpha_D = {t2[1]}, N_c = {t2[2]:.1e}, D_c = {t2[3]:.1e})")
    print("    overfitting delta L = L(N, D) / L(N, inf) - 1 against the combination N^(alpha_N/alpha_D) / D:")
    for n, D, L in sorted(grid, key=lambda q: q[0] ** (a_N / a_D) / q[1]):
        print(f"      N {n:6,d}  D {D:7,d}   N^{a_N / a_D:.2f}/D = {n ** (a_N / a_D) / D:9.3g}   measured {L / final[n] - 1:6.3f}"
              f"   formula {delta_L(n, D, a_N, a_D, N_c, D_c):6.3f}")
    x = 1.02 ** (1 / a_D) - 1
    print(f"    data for less than a 2% penalty: D > {D_c / x / N_c ** (a_N / a_D):.3g} N^{a_N / a_D:.2f}"
          f" (paper: D > 5e3 N^0.74); 8x the parameters needs {8 ** (a_N / a_D):.1f}x the data (paper: about 5x)")

    # ---- 5. Critical batch size and the adjusted compute frontier ----
    section("[5] Critical batch size: steps S and tokens E to reach a loss at different batch sizes (d_model 12)", t0)
    targets = [2.6, 2.45, 2.3]
    hits = {}
    for b in (4, 8, 16, 32, 64):
        m = make_model(V, 12)
        got, every = {}, max(5, int(80 / b ** 0.5))

        def check(S):
            if S % every == 0:
                v = evaluate(m, valid, n_batches=2)
                for t in targets:
                    if t not in got and v <= t:
                        got[t] = S
            return len(got) == len(targets) or S >= 2500

        train_lm(m, train, 10 ** 7, b, LR_SCALE * paper_lr(m.N), warmup=50, callback=check)
        hits[b] = got
        print(f"    batch {b:3d} x {N_CTX} = {b * N_CTX:5,d} tokens:  " + "   ".join(
            f"L {t}: S {got[t]:5d}, E {got[t] * b * N_CTX:8,d}" if t in got else f"L {t}: not reached" for t in targets))
    bc = []
    for t in targets:
        S = [hits[b][t] for b in hits if t in hits[b]]
        E = [hits[b][t] * b * N_CTX for b in hits if t in hits[b]]
        S_min, E_min, B_crit = fit_critical_batch(S, E)
        bc.append((t, B_crit))
        print(f"    L {t}: S_min {S_min:6.1f}  E_min {E_min:9,.0f}  B_crit = E_min / S_min = {B_crit:6.0f} tokens")
    inv_aB, Lc = fit_power_law([q[0] for q in bc], [q[1] for q in bc])
    B_star = Lc ** inv_aB
    print(f"    fit B_crit(L) = B_* / L^(1/alpha_B): alpha_B = {1 / inv_aB:.3f}, B_* = {B_star:.3g} tokens"
          f" (paper: alpha_B = {PAPER['alpha_B']}, B_* = 2e8 tokens; B_crit doubles every {100 * (1 - 0.5 ** (1 / inv_aB)):.0f}%"
          " fall in loss, paper 13%)")
    adj = {n: [(adjust_compute(p["compute"], B, B_star / p["loss"] ** inv_aB), p["loss"]) for p in c] for n, c in curves.items()}
    fr = compute_frontier(adj, n_points=12)
    aCm, _ = fit_power_law([f[0] for f in fr], [f[1] for f in fr])
    pN = float(np.polyfit(np.log([f[0] for f in fr]), np.log([f[2] for f in fr]), 1)[0])
    print(f"    C_min = C / (1 + B / B_crit(L)) on the ladder's curves (B = {B:,} tokens): alpha_C_min = {aCm:.3f}"
          f" (paper {PAPER['alpha_C_min']}), best N ~ C_min^{pN:.2f} (paper {PAPER['p_N']})")
    print(f"    our B_crit was measured between losses {targets[-1]} and {targets[0]}; the ladder reaches {min(final.values()):.2f},"
          " so below the measured range B_crit(L) is extrapolated")

    # ---- 6. Summary ----
    section("[6] Exponents, ours (characters, N from 384 to 24,576, CPU) and the paper's (BPE, N up to 1.5e9)", t0)
    for name, ours, paper in [("alpha_N  from L(N)", aN, PAPER["alpha_N"]), ("alpha_N  from L(N, D)", a_N, t2[0]),
                              ("alpha_D  from L(D)", aD, PAPER["alpha_D"]), ("alpha_D  from L(N, D)", a_D, t2[1]),
                              ("alpha_C  fixed batch", aC, PAPER["alpha_C"]), ("alpha_C_min", aCm, PAPER["alpha_C_min"]),
                              ("alpha_B", 1 / inv_aB, PAPER["alpha_B"]), ("N_opt exponent (C_min)", pN, PAPER["p_N"])]:
        print(f"    {name:26s} ours {ours:6.3f}   paper {paper}")
    print("    Settings changed from the paper: characters (56 symbols) instead of BPE tokens (50,257); TinyStories instead of")
    print("    WebText2; n_ctx 32 instead of 1,024; B = 1,024 tokens instead of 2^19; 1,500 steps with 75 of warmup instead of")
    print("    250,000 with 3,000; peak learning rate 4 x LR(N) for these short runs; no dropout in the limited-data runs (the")
    print("    paper uses 10%); early stopping on a validation set with the test loss reported; B_crit measured on one model size;")
    print("    every model has 2 layers and width 4 to 32. Our models are 5 to 8 orders of magnitude smaller than the paper's and")
    print("    the larger ones are not trained to convergence, so the exponents compare the method, not the paper's values.")
    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

