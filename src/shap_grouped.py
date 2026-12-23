import numpy as np
import shap


def grouped_shap(model, X, background, group="feature", nsamples=300,
                 n_bg=20, seed=42, verbose=True):
    """
    Kernel SHAP where a whole feature (all timesteps) or a whole timestep (all features)
    is one player. Works with any Keras model; no gradients needed.

    X          : (n, T, F) windows to explain
    background : (B, T, F) reference windows from the training set
    group      : "feature" -> (n, F) importance of each input feature
                 "time"    -> (n, T) importance of each timestep in the window
    returns    : shap_values (n, G), base_values (n,)
    """
    rng = np.random.default_rng(seed)
    n, T, F = X.shape
    bg = background[rng.choice(len(background), min(n_bg, len(background)), replace=False)]
    B = len(bg)
    G = F if group == "feature" else T
    sv = np.zeros((n, G))
    base = np.zeros(n)

    for i in range(n):
        x = X[i]                                               # (T, F)

        def f(M):                                              # M: (m, G) coalition masks
            M = np.asarray(M)
            m = M.shape[0]
            if group == "feature":
                keep = M[:, None, None, :] > 0.5               # (m,1,1,F)
            else:
                keep = M[:, None, :, None] > 0.5               # (m,1,T,1)
            hybrid = np.where(keep, x[None, None], bg[None])   # (m, B, T, F)
            p = model.predict(hybrid.reshape(-1, T, F), verbose=0, batch_size=4096)
            return np.asarray(p).reshape(m, B).mean(axis=1)    # average over background windows

        expl = shap.KernelExplainer(f, np.zeros((1, G)))
        vals = expl.shap_values(np.ones((1, G)), nsamples=nsamples, silent=True)
        sv[i] = np.array(vals).reshape(-1)[:G]
        base[i] = float(np.ravel(expl.expected_value)[0])
        if verbose and (i + 1) % 20 == 0:
            print(f"  explained {i + 1}/{n}", flush=True)
    return sv, base