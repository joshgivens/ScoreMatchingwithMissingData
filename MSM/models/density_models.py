# %%
from abc import abstractmethod
import torch
from torch import nn
from torch.autograd import grad
from typing import Union

from .base import fc_nn


class UDensity(nn.Module):
    # Set-up way to check that at least one of udensity and ldensity is implemented
    # def __init_subclass__(cls, **kwargs):
    #     super().__init_subclass__(**kwargs)
    #     if (not any('ldensity' in B.__dict__ for B in cls.__mro__)
    #             and not any('foward' in B.__dict__ for B in cls.__mro__)):
    #         raise TypeError(f"Can't instantiate class {cls.__name__} without defining 'ldensity' or 'forward'")
    #     if not any("__init__" in B.__dict__ for B in cls.__mro__):
    #         raise TypeError(f"Can't instantiate class {cls.__name__} without defining '__init__'")

    @abstractmethod
    def __init__(self):
        nn.Module.__init__(self)

    def log_prob(self, X: torch.Tensor) -> torch.Tensor:
        return torch.log(self.forward(X))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_prob(X))

    def score(self, X: torch.Tensor, require_grad=True) -> torch.Tensor:
        X.requires_grad_(True)
        ldensity = self.log_prob(X)
        grad_density = grad(torch.sum(ldensity), X, create_graph=require_grad)
        return grad_density[0]


class MargUDensity(UDensity):
    @abstractmethod
    def generate_conditional(self, X: torch.Tensor, ind, neg_ind):
        pass

    def marg_log_prob(self, X: torch.Tensor, ind, neg_ind):
        return torch.log(self.marg_density(X, ind, neg_ind))

    def marg_density(self, X: torch.Tensor, ind, neg_ind):
        return torch.exp(self.marg_log_prob(X, ind, neg_ind))


class NormalDensity(MargUDensity):
    def __init__(self, dim=None, mean: Union[torch.Tensor, None] = None,
                 Precision: Union[torch.Tensor, None] = None, normalised=False,
                 boundary_func=None):
        nn.Module.__init__(self)
        if dim is None and (mean is None or Precision is None):
            raise ValueError("Precision and mean must be provided if dim is not")
        dim = dim if dim is not None else mean.shape[0]
        # Set up default values
        V_sqrt = torch.randn(dim, dim)
        Precision = torch.inverse(V_sqrt.T @ V_sqrt) if Precision is None else Precision
        mean = torch.randn(dim) if mean is None else mean
        # Set up parameters
        self.mean = nn.Parameter(mean.detach().clone())
        self.Precision = nn.Parameter(Precision.detach().clone())

        self.normalised = normalised
        self.boundary_func = boundary_func

    def log_prob(self, X: torch.Tensor) -> torch.Tensor:
        centred_x = X - self.mean
        mahalanobis = -0.5 * torch.sum((centred_x @ self.Precision) * centred_x, dim=-1)
        if self.boundary_func is None:
            return mahalanobis
        else:
            # If boundary function set all points outside boundary to -inf
            boundary_val = self.boundary_func(X)
            return torch.where(boundary_val, mahalanobis, -torch.inf)

    def generate_conditional(self, X: torch.Tensor, ind, neg_ind):
        if self.boundary_func is not None:
            raise NotImplementedError("This method isn't implemented for truncated distributions")
        h_val = (self.Precision@self.mean).squeeze()
        cond_prec = self.Precision[neg_ind][:, neg_ind]
        cond_cov = cond_prec.inverse()
        cond_cholcov = torch.linalg.cholesky(cond_cov)
        cond_hs = h_val[neg_ind]-X[:, ind]@self.Precision[ind, :][:, neg_ind]
        cond_means = cond_hs@cond_cov

        # Generate
        imputing_samples = torch.randn(X.shape[0], len(neg_ind), device=X.device)
        imputed_samples = imputing_samples@cond_cholcov.T + cond_means
        return imputed_samples

    def marg_ldensity(self, X: torch.Tensor, ind, neg_ind):
        if self.boundary_func is not None:
            raise NotImplementedError("This method isn't implemented for truncated distributions")
        Prec_00 = self.Precision[ind, :][:, ind]
        Prec_01 = self.Precision[ind, :][:, neg_ind]
        Prec_10 = self.Precision[neg_ind, :][:, ind]
        Prec_11 = self.Precision[neg_ind, :][:, neg_ind]
        marg_X = X[:, ind]
        marg_mean = self.mean[ind]
        marg_Prec = Prec_00 - Prec_01 @ torch.linalg.solve(Prec_11, Prec_10)
        centred_x = marg_X - marg_mean
        mahalanobis = -0.5 * torch.sum((centred_x @ marg_Prec) * centred_x, dim=-1)
        if self.normalised:
            normalising_constant = 0.5 * torch.logdet(marg_Prec / (2 * torch.pi))
        else:
            normalising_constant = 0
        return normalising_constant + mahalanobis


class NormalSpecialParam(NormalDensity):
    @abstractmethod
    def __init__(self):
        nn.Module.__init__(self)

    @abstractmethod
    def update_params(self):
        """Updates dowsntream parameters to be used in actual calculations.
        """
        pass

    def log_prob(self, X: torch.Tensor) -> torch.Tensor:
        self.update_params()
        return super().log_prob(X)

    def generate_conditional(self, X: torch.Tensor, ind, neg_ind):
        self.update_params()
        return super().generate_conditional(X, ind, neg_ind)

    def marg_ldensity(self, X: torch.Tensor, ind, neg_ind):
        self.update_params()
        return super().marg_ldensity(X, ind, neg_ind)


class NormalCholDensity(NormalSpecialParam):
    def __init__(self, dim=None, mean: Union[torch.Tensor, None] = None,
                 Precision: Union[torch.Tensor, None] = None, normalised=False, boundary_func=None):
        nn.Module.__init__(self)
        if dim is None and (mean is None or Precision is None):
            raise ValueError("Precision and mean must be provided if dim is not")
        dim = dim if dim is not None else mean.shape[0]
        # Set up default values for Precision and mean
        mean = torch.randn(dim) if mean is None else mean
        if Precision is None:
            temp_cholprec = torch.tril(torch.randn(dim, dim))
            # Make diagonal positive
            temp_cholprec = torch.diag_embed(torch.sign(temp_cholprec.diagonal()))*temp_cholprec
        else:
            temp_cholprec = torch.linalg.cholesky(Precision)

        # V_sqrt = torch.randn(dim, dim)
        # Precision = torch.inverse(V_sqrt.T @ V_sqrt) if Precision is None else Precision
        # Set up parameters
        self.mean = nn.Parameter(mean.detach().clone())
        self.chol_Precision = nn.Parameter(temp_cholprec.detach().clone())

        # Register the Precision as a buffer so that it saves in statedicts
        self.dim = self.mean.shape[0]
        self.register_buffer("Precision", torch.eye(dim))
        self.normalised = normalised
        self.boundary_func = boundary_func

    def update_params(self):
        self.Precision = self.chol_Precision @ self.chol_Precision.T


class NormalDiagDensity(NormalSpecialParam):
    def __init__(self, dim=None, mean: Union[torch.Tensor, None] = None,
                 variance: Union[torch.Tensor, None] = None, normalised=False, boundary_func=None):
        nn.Module.__init__(self)
        # Check if dim or parameters are provided
        if dim is None and (mean is None or variance is None):
            raise ValueError("Precision and mean must be provided if dim is not")
        dim = dim if dim is not None else mean.shape[0]
        # Set up parameters
        variance = torch.randn(dim) if variance is None else variance
        mean = torch.randn(dim) if mean is None else mean
        self.log_std = nn.Parameter(torch.log(torch.sqrt(variance.detach().clone())))
        self.mean = nn.Parameter(mean.detach().clone())

        self.dim = self.mean.shape[0]
        self.register_buffer("Precision", torch.diag_embed(torch.exp(-2*self.log_std)))

        self.normalised = normalised
        self.boundary_func = boundary_func

    def update_params(self):
        self.Precision = torch.diag_embed(torch.exp(-2*self.log_std))


class NormalSymDensity(NormalSpecialParam):
    def __init__(self, dim=None, mean: Union[torch.Tensor, None] = None,
                 Precision: Union[torch.Tensor, None] = None, normalised=False, boundary_func=None):
        nn.Module.__init__(self)
        if dim is None and (mean is None or Precision is None):
            raise ValueError("Precision and mean must be provided if dim is not")
        dim = dim if dim is not None else mean.shape[0]
        mean = torch.randn(dim) if mean is None else mean
        V_sqrt = torch.randn(dim, dim)
        Precision = torch.inverse(V_sqrt.T @ V_sqrt) if Precision is None else Precision
        self.dim = mean.shape[0]
        self.prec_ind = torch.tril_indices(dim, dim, offset=-1)

        # # ############# Old Method #############
        # # Set up precision as diagonal and off-diagonal
        # off_diag_d = int(dim*(dim-1)/2)
        # prec_diag = torch.randn(dim) if Precision is None else Precision.diag()

        # Init parameters
        self.mean = nn.Parameter(mean.detach().clone())
        self.prec_off = nn.Parameter(Precision[self.prec_ind[0], self.prec_ind[1]].detach().clone())
        self.prec_diag = nn.Parameter(torch.sqrt(torch.diagonal(Precision.detach().clone())))
        self.register_buffer("Precision", Precision)
        self.normalised = normalised
        self.boundary_func = boundary_func

    def update_params(self):
        # Set diagonal
        self.Precision = torch.diag_embed(self.prec_diag**2)
        # Set off-diagonals
        self.Precision[self.prec_ind[0], self.prec_ind[1]] = self.prec_off
        self.Precision[self.prec_ind[1], self.prec_ind[0]] = self.prec_off


class FCNNDensity(UDensity):
    def __init__(self, xdim: int, hidden_dim: list[int], activation=nn.ReLU()):
        super().__init__()
        self.indim = xdim
        self.hidden_dim = hidden_dim
        # Create main FCNN model
        self.model = fc_nn(self.indim, self.hidden_dim, 1, activation=activation)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        g_x = self.model(x).squeeze(dim=-1)
        return g_x


class MissProb(nn.Module):
    prob_lower_bound = torch.exp(torch.tensor([-100]))

    @abstractmethod
    def __init__(self):
        nn.Module.__init__(self)

    def marginal_miss_probs(self, X):
        return torch.exp(self.marginal_miss_lprobs(X))

    def marginal_miss_lprobs(self, X):
        return torch.log(torch.clamp(self.marginal_miss_probs(X), min=self.prob_lower_bound))

    def forward(self, X: torch.Tensor, mask, return_marginals=False) -> torch.Tensor:
        miss_probs = self.marginal_miss_probs(X)
        pattern_probs = miss_probs*(1-mask) + mask*(1-miss_probs)
        if return_marginals:
            return torch.prod(pattern_probs, dim=1), miss_probs
        else:
            return torch.prod(pattern_probs, dim=1)

    def log_prob(self, X: torch.Tensor, mask, return_marginals=False) -> torch.Tensor:
        miss_lprobs = self.marginal_miss_lprobs(X)
        pattern_probs = miss_lprobs*(1-mask) + mask*(torch.log1p(-torch.exp(miss_lprobs)))
        if return_marginals:
            return torch.sum(pattern_probs, dim=1), miss_lprobs
        else:
            return torch.sum(pattern_probs, dim=1)


class MissProb_ind(nn.Module):
    @abstractmethod
    def __init__(self):
        nn.Module.__init__(self)

    def marginal_miss_probs(self, X):
        return torch.exp(self.marginal_miss_lprobs(X))

    def marginal_miss_lprobs(self, X):
        return torch.clamp(torch.log(self.marginal_miss_probs(X)), min=-100)

    def forward(self, X: torch.Tensor, ind, neg_ind, return_marginals=False) -> torch.Tensor:
        miss_probs = self.marginal_miss_probs(X)
        pattern_probs_ind = 1-miss_probs[:, ind]
        pattern_probs_negind = miss_probs[:, neg_ind]
        final_prob = torch.prod(torch.cat([pattern_probs_ind, pattern_probs_negind], dim=1), dim=1)
        if return_marginals:
            return final_prob, miss_probs
        else:
            return final_prob

    def log_prob(self, X: torch.Tensor, ind, neg_ind, return_marginals=False) -> torch.Tensor:
        miss_lprobs = self.marginal_miss_lprobs(X)
        pattern_probs_ind = torch.log1p(-torch.exp(miss_lprobs[:, ind]))
        pattern_probs_negind = miss_lprobs[:, neg_ind]
        final_lprob = torch.sum(torch.cat([pattern_probs_ind, pattern_probs_negind], dim=1), dim=1)
        if return_marginals:
            return final_lprob, miss_lprobs
        else:
            return final_lprob
