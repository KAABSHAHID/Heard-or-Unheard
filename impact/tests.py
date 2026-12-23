import numpy as np
from scipy.stats import spearmanr

hours = np.array([65,100,65,100,50,65,86,100])

wer = np.array([
    0.2002,
    0.3318,
    0.1447,
    0.1556,
    0.4252,
    0.3265,
    0.3256,
    0.3183
])

cer = np.array([
    0.1024,
    0.1240,
    0.0820,
    0.0822,
    0.1575,
    0.1486,
    0.1334,
    0.1335
])

rho_wer, p_wer = spearmanr(hours, wer)
rho_cer, p_cer = spearmanr(hours, cer)

print("WER")
print(rho_wer, p_wer)

print("CER")
print(rho_cer, p_cer)


import numpy as np
from scipy.stats import spearmanr

rng = np.random.default_rng(42)

def bootstrap_spearman(x, y, n_boot=10000):

    n = len(x)
    rhos = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)

        rho, _ = spearmanr(x[idx], y[idx])

        if not np.isnan(rho):
            rhos.append(rho)

    rhos = np.array(rhos)

    ci = np.percentile(rhos, [2.5,97.5])

    return np.median(rhos), ci

rho_boot_wer, ci_wer = bootstrap_spearman(hours, wer)
rho_boot_cer, ci_cer = bootstrap_spearman(hours, cer)

print("WER")
print(rho_boot_wer)
print(ci_wer)

print("CER")
print(rho_boot_cer)
print(ci_cer)