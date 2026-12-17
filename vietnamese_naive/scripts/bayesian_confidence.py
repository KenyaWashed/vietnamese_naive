#!/usr/bin/env python
"""
Compute a Bayesian posterior probability that Vietnamese accuracy >= English accuracy.

We model each answer as a Bernoulli trial (correct/incorrect). Given n_vie correct out of N_vie
questions and n_eng correct out of N_eng questions, we compute:

    p = Pr[θ_vie >= θ_eng | data]

using Beta posteriors with Beta(1,1) (uniform) priors.

Posterior for Vietnamese accuracy:  θ_vie ~ Beta(1 + n_vie, 1 + N_vie - n_vie)
Posterior for English accuracy:   θ_eng ~ Beta(1 + n_eng, 1 + N_eng - n_eng)

The probability that θ_vie >= θ_eng can be computed via integration (see
Mosimann 1962; or use numpyro for Monte Carlo). Here we provide a quick analytic
approximation using SciPy's beta.cdf.

Usage
-----
```bash
python scripts/bayesian_confidence.py \
    --n_vie_correct 120 --n_vie_total 200 \
    --n_eng_correct 130 --n_eng_total 200 \
    --alpha 1 --beta 1
```
"""
import argparse
from scipy.stats import beta as beta_dist

def posterior_probability(n_vie_correct: int, n_vie_total: int,
                          n_eng_correct: int, n_eng_total: int,
                          alpha_vie: float = 1.0, beta_vie: float = 1.0,
                          alpha_eng: float = 1.0, beta_eng: float = 1.0) -> float:
    """
    Compute Pr[θ_vie >= θ_eng] under independent Beta posteriors.

    We approximate the probability by numerical integration:
        ∫_0^1 P(θ_vie >= t) * p_eng(t) dt
    where θ_vie ~ Beta(a_vie, b_vie) and θ_eng ~ Beta(a_eng, b_eng).
    """
    a_vie = alpha_vie + n_vie_correct
    b_vie = beta_vie + n_vie_total - n_vie_correct
    a_eng = alpha_eng + n_eng_correct
    b_eng = beta_eng + n_eng_total - n_eng_correct

    # Monte‑Carlo integration for robustness (100k samples)
    import numpy as np
    rng = np.random.default_rng(42)
    theta_vie = rng.beta(a_vie, b_vie, size=200_000)
    theta_eng = rng.beta(a_eng, b_eng, size=200_000)
    prob = (theta_vie >= theta_eng).mean()
    return float(prob)


def main():
    parser = argparse.ArgumentParser(description="Bayesian confidence that Vietnamese ≥ English")
    parser.add_argument("--n_vie_correct", type=int, required=True, help="Number of correct Vietnamese answers")
    parser.add_argument("--n_vie_total", type=int, required=True, help="Total number of Vietnamese questions")
    parser.add_argument("--n_eng_correct", type=int, required=True, help="Number of correct English answers")
    parser.add_argument("--n_eng_total", type=int, required=True, help="Total number of English questions")
    parser.add_argument("--alpha_vie", type=float, default=1.0, help="Prior alpha for Vietnamese")
    parser.add_argument("--beta_vie", type=float, default=1.0, help="Prior beta for Vietnamese")
    parser.add_argument("--alpha_eng", type=float, default=1.0, help="Prior alpha for English")
    parser.add_argument("--beta_eng", type=float, default=1.0, help="Prior beta for English")
    parser.add_argument("--threshold", type=float, default=0.99, help="Confidence threshold (default 0.99)")
    args = parser.parse_args()

    prob = posterior_probability(
        args.n_vie_correct, args.n_vie_total,
        args.n_eng_correct, args.n_eng_total,
        args.alpha_vie, args.beta_vie,
        args.alpha_eng, args.beta_eng,
    )

    print(f"Posterior Pr[θ_vie >= θ_eng | data] = {prob:.4f}")
    if prob >= args.threshold:
        print("✅ Confidence > {:.2f}: ACCEPT — Vietnamese model performs at least as well as English model.".format(args.threshold))
    else:
        print("❌ Confidence < {:.2f}: REJECT — need more data or a larger model.".format(args.threshold))


if __name__ == "__main__":
    main()
