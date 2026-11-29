"""L2 logistic regression fit to convergence, shared by every logistic model the paper reports.

The paper's model is LogisticRegression(lbfgs, L2, C=4.0). Earlier scripts capped lbfgs/saga at 80-400 iterations with
tol 1e-3 or 1e-4 and silenced the warnings, so most fits stopped well short of the optimum (an FE-only fit stopped after
13 iterations; FE + content and the origin x genre models after 200-400, where the optimum takes several thousand).
ConvergedLR keeps the model (lbfgs, L2, C=4.0) and fits it with tol 1e-8, raising instead of returning an unconverged fit.

Conditioning: columns whose values are not all 0/1 (title age, runtime, dyadic distances, trade, ...) are divided by
their standard deviation for the fit, and the coefficients are mapped back, so coef_, intercept_ and predict_proba are on
the original scale and callers need no change. The L2 penalty therefore applies to those coefficients per SD of their
column. On D_main this moves interaction log-ORs by at most 0.0016 against an unscaled fit run to tol 1e-8, leaves
held-out AUC unchanged to five decimals, and needs roughly a quarter of the iterations.
"""
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

TOL = 1e-8
MAX_ITER = 50000


def column_scales(X):
    """Standard deviation of every column whose values are not all 0/1, and 1 for the 0/1 columns."""
    n, k = X.shape
    s = np.ones(k)
    if sparse.issparse(X):
        Xc = X.tocsc()
        for j in range(k):
            vals = Xc.data[Xc.indptr[j]:Xc.indptr[j + 1]]
            if vals.size and not np.all(vals == 1.0):
                mean = vals.sum() / n
                sd = np.sqrt(max((vals ** 2).sum() / n - mean ** 2, 0.0))
                s[j] = sd if sd > 0 else 1.0
    else:
        X = np.asarray(X, dtype=float)
        for j in range(k):
            col = X[:, j]
            if not np.isin(col, (0.0, 1.0)).all():
                sd = col.std()
                s[j] = sd if sd > 0 else 1.0
    return s


class ConvergedLR(LogisticRegression):
    def __init__(self, C=4.0, tol=TOL, max_iter=MAX_ITER, random_state=42, scale=True):
        super().__init__(solver="lbfgs", penalty="l2", C=C, tol=tol, max_iter=max_iter, random_state=random_state)
        self.scale = scale

    def fit(self, X, y, sample_weight=None):
        s = column_scales(X) if self.scale else np.ones(X.shape[1])
        if sparse.issparse(X):
            Xs = (X.tocsr() @ sparse.diags(1.0 / s)).tocsr()
        else:
            Xs = np.asarray(X, dtype=float) / s
        super().fit(Xs, y, sample_weight=sample_weight)
        if self.n_iter_.max() >= self.max_iter:
            raise RuntimeError(f"logistic fit did not converge within {self.max_iter} iterations (tol {self.tol})")
        self.coef_ = self.coef_ / s
        return self


def make_lr(**kw):
    return ConvergedLR(**kw)
