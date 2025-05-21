from abc import abstractmethod, ABC
import numpy as np
import torch
from torch import distributions as dists
from torch import nn
from typing import Literal, Tuple, Union
from types import MappingProxyType
from ..base import fc_nn
normal = dists.Normal(0, 1)


class Imputer(ABC, nn.Module):
    @abstractmethod
    def __init__(self):
        nn.Module.__init__(self)

    @abstractmethod
    def impute_sample(self, X_cond, mask, ncopies, return_all=False) -> torch.Tensor:
        raise NotImplementedError


class ConstantImputer(Imputer):
    def __init__(self, value: torch.Tensor):
        super().__init__()
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(value)
        self.value = value

    def impute_sample(self, X_cond: torch.Tensor, mask: torch.Tensor, ncopies: int = 1,
                      return_all=False, **kwargs) -> torch.Tensor:
        return_sample = torch.where(mask == 1, X_cond, self.value.expand(ncopies, *X_cond.shape))
        if not return_all:
            return return_sample
        else:
            return return_sample, None


class NormalImputer(Imputer):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        # Register Parameters. For now they are just buffers as we may be updating them manually.
        self.mean: torch.Tensor
        self.log_std: torch.Tensor
        self.register_buffer("mean", mean.clone().detach())
        self.register_buffer("log_std", torch.log(std).clone().detach())
        self.dim = mean.shape[0]

    def impute_sample(self, X_cond: torch.Tensor, mask: torch.Tensor,
                      ncopies=10, sample=Union[torch.Tensor, None], return_all=False) -> torch.Tensor:
        """Impute samples from the conditional distribution

        Args:
            X_cond (torch.Tensor): Data to condition on
            mask (torch.Tensor): Points in data to condition on (1 for conditioning, 0 for points to impute)
            ncopies (int, optional): Number of imputation per sample. Defaults to 10.
            sample (torch.Tensor, optional): A sample to impute with. Defaults to None.

        Returns:
            torch.Tensor: The imputed sample.
        """
        if sample is not None:
            X_miss = sample.to(X_cond.device)
        else:
            X_miss = self.mean + torch.randn(ncopies, *X_cond.shape, device=X_cond.device) * torch.exp(self.log_std)
        X_imputed = X_cond * mask + X_miss * (1 - mask)
        if not return_all:
            return X_imputed
        else:
            return X_imputed, None


class VariationalDensity(Imputer):
    has_sample_and_log_prob = False

    def __init__(self):
        nn.Module.__init__(self)

    def log_prob(self, X, mask):
        return torch.log(self.forward(X, mask))

    def forward(self, X, mask):
        return torch.exp(self.log_prob(X, mask))

    @abstractmethod
    def impute_sample(self, X_cond, mask, ncopies, return_all=False) -> torch.Tensor:
        raise NotImplementedError

    def impute_sample_and_log_prob(self, X_cond, mask, ncopies) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class VariationalNormalDensity(VariationalDensity):
    has_sample_and_log_prob = True

    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def moment_model(self, X_cond, mask):
        pass

    def log_prob(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Provide doncidtional Log density

        Args:
            X (torch.Tensor): Tnsor containing all x values (both conditioning and evaluation)
            mask (torch.Tensor): mask indicating wheter to condition or not (1 for conditioning, 0 for evaluation)

        Returns:
            torch.Tensor: The conditional log density for each sample
        """
        miss_dims = torch.sum(1-mask, dim=-1)
        moments = self.moment_model(X, mask)
        mean = moments[0]
        log_std = moments[1]
        mahalanobis = (X - mean) ** 2 * torch.exp(-2. * log_std)
        e = -0.5 * torch.sum((1-mask)*(mahalanobis), dim=-1)
        reg = torch.sum(-log_std*(1-mask), dim=-1)
        c = np.log(2 * np.pi) * miss_dims * -0.5
        return e + reg + c

    def impute_sample(self, X_cond: torch.Tensor, mask: torch.Tensor,
                      ncopies=10, sample: Union[torch.Tensor, None] = None, return_all=False) -> torch.Tensor:
        """Impute samples from the conditional distribution

        Args:
            X_cond (torch.Tensor): Data to condition on
            mask (torch.Tensor): Points in data to condition on (1 for conditioning, 0 for points to impute)
            ncopies (int, optional): Number of imputation per sample. Defaults to 10.
            sample (torch.Tensor, optional): A sample to impute with. Defaults to None.

        Returns:
            torch.Tensor: The imputed sample.
        """
        if sample is not None:
            X_miss = sample.to(X_cond.device)
        else:
            moments = self.moment_model(X_cond, mask)
            mean = moments[0]
            std = torch.exp(moments[1])
            X_miss = mean + torch.randn(ncopies, *X_cond.shape, device=X_cond.device) * std
        X_imputed = X_cond * mask + X_miss * (1 - mask)
        if not return_all:
            return X_imputed
        else:
            return X_imputed, None

    def impute_sample_and_log_prob(self, X_cond: torch.Tensor, mask: torch.Tensor,
                                   ncopies=10) -> Tuple[torch.Tensor, torch.Tensor]:
        moments = self.moment_model(X_cond, mask)
        mean = moments[0]
        std = torch.exp(moments[1])
        z_sample = torch.randn(ncopies, *X_cond.shape, device=X_cond.device)
        z_sample_log_prob = normal.log_prob(z_sample)
        x_log_prob = ((z_sample_log_prob - moments[1])*(1-mask)).sum(-1)

        X_miss = mean + z_sample * std
        X_imputed = X_cond * mask + X_miss * (1 - mask)
        return X_imputed, x_log_prob


class VariationalFullNormalDensity(VariationalDensity):
    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def moment_model(self, X_cond, mask) -> torch.Tensor:
        pass

    def log_prob(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        prec_terms = (1-mask).unsqueeze(-1)@((1-mask).unsqueeze(-2))
        moments = self.moment_model(X, mask)
        mean = moments[0]
        prec_chol = moments[1]
        Precision = prec_chol@prec_chol.transpose(-2, -1)
        # Make missing terms identity
        Precision = Precision*prec_terms + torch.eye(X.shape[-1], device=next(self.parameters()).device)*(1-prec_terms)

        centred_x = X - mean
        mahalanobis = torch.sum((1-mask)*(centred_x.unsqueeze(-2) @ Precision).squeeze(-2) * centred_x, dim=-1)

        reg = -2*torch.sum(torch.log(torch.diagonal(prec_chol, dim1=-2, dim2=-1))*(1-mask), dim=-1)
        c = np.log(2 * np.pi)*torch.sum(1-mask, dim=-1)
        return -0.5*(mahalanobis + reg + c)

    def impute_sample(self, X_cond: torch.Tensor, mask: torch.Tensor, ncopies=10,
                      sample=None, return_all=False) -> torch.Tensor:
        if sample is not None:
            X_miss = sample.to(X_cond.device)
        else:
            moments = self.moment_model(X_cond, mask)
            mean = moments[0]
            prec_sqrt = moments[1]
            # Add 0.1 to diagonal to make sure it is positive definite and make diagonal positive
            # prec_sqrt = prec_sqrt*torch.eye(prec_sqrt.shape[-1])*torch.sign(prec_sqrt)
            # prec_sqrt = prec_sqrt + torch.eye(prec_sqrt.shape[-1])*0.1

            X_miss = torch.randn(ncopies, *X_cond.shape, device=X_cond.device) * (1-mask)
            X_miss = torch.linalg.solve_triangular(prec_sqrt, X_miss.unsqueeze(-2), left=False, upper=False).squeeze(-2)
            X_miss = X_miss + mean
        X_imputed = X_cond * mask + X_miss * (1 - mask)
        if not return_all:
            return X_imputed
        else:
            return X_imputed, None

    # def impute_sample_and_log_prob(self, X_cond: torch.Tensor, mask: torch.Tensor, ncopies=10):
    #     moments = self.moment_model(X_cond, mask)
    #     mean = moments[0]
    #     prec_chol = moments[1]
    #     z_sample = torch.randn(ncopies, *X_cond.shape, device=X_cond.device)
    #     z_sample_log_prob = normal.log_prob(z_sample)*(1-mask)
    #     jacobian_correction = torch.sum(torch.log(torch.diagonal(prec_chol, dim1=-2, dim2=-1)), dim=-1)
    #     x_log_prob = ((z_sample_log_prob+jacobian_correction)*(1-mask)).sum(-1)
    #     X_miss = torch.linalg.solve_triangular(prec_chol, z_sample.unsqueeze(-2), left=False, upper=False).squeeze(-2)
    #     X_miss = X_miss + mean
    #     X_imputed = X_cond * mask + X_miss * (1 - mask)
    #     return X_imputed, x_log_prob


class MLP(nn.Module):  # the standard architecture used in the encoder of iwae
    def __init__(self, in_features, hidden_dims: list = [200, 200], af=nn.Tanh(),  **kwargs):
        super().__init__()
        self.af = af
        self.model = fc_nn(in_features, hidden_dims[:-1], hidden_dims[-1], self.af, final_bias=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)


class MomentMLPProd(nn.Module):
    def __init__(self, in_features, **kwargs):
        super().__init__()
        self.tau = torch.nn.Parameter(torch.rand(1))
        submodule = MLP(in_features, **kwargs)
        self.model = nn.Sequential(submodule, submodule.af)

    def forward(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.model(X*mask+(1-mask)*self.tau)


class MomentMLPStack(nn.Module):
    def __init__(self, in_features, preprocess_layers=5, **kwargs):
        super().__init__()
        self.preprocess_layers = preprocess_layers
        self.in_features = in_features
        self.pre_process_layer = nn.Linear(2, self.preprocess_layers)
        submodule = MLP(in_features*preprocess_layers, **kwargs)
        self.model = nn.Sequential(submodule, submodule.af)

    def forward(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        data = torch.stack([X, mask], dim=-1)
        out = self.pre_process_layer(data)
        out = self.model(out.view(-1, int(self.in_features*self.preprocess_layers)))
        return out


class MomentMLPCat(nn.Module):
    def __init__(self, in_features, **kwargs):
        super().__init__()
        submodule = MLP(2*in_features, **kwargs)
        self.model = nn.Sequential(submodule, submodule.af)

    def forward(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        data = torch.cat([X, mask], dim=-1)
        out = self.model(data)
        return out


_model_dict = {
    "prod": MomentMLPProd,
    "stacked": MomentMLPStack,
    "cat": MomentMLPCat
}


class VariationalMLPNormal(VariationalNormalDensity):
    model_dict = MappingProxyType(_model_dict)

    def __init__(self, dim, misstype: Literal["prod", "stacked", "cat"] = "prod",
                 **kwargs):
        nn.Module.__init__(self)
        self.misstype = misstype
        self.model = self.model_dict[misstype](dim, **kwargs)
        model_outdim = self.model.model[-2].model[-1].out_features
        self.mean = nn.Linear(model_outdim, dim)
        self.log_std = nn.Linear(model_outdim, dim)

    def moment_model(self, X_cond, mask):
        model_out = self.model(X_cond, mask)
        mean = self.mean(model_out)*(1-mask)
        log_std = self.log_std(model_out)*(1-mask)
        return torch.stack([mean, log_std], dim=0)


class VariationalMLPConstVarNormal(VariationalNormalDensity):
    model_dict = MappingProxyType(_model_dict)

    def __init__(self, dim, misstype: Literal["prod", "stacked", "cat"] = "prod",
                 std=None, **kwargs):
        nn.Module.__init__(self)
        self.misstype = misstype
        self.model = self.model_dict[misstype](dim, **kwargs)
        model_outdim = self.model.model[-2].model[-1].out_features
        self.mean = nn.Linear(model_outdim, dim)
        if std is None:
            std = torch.exp(torch.randn(dim)/10)
        self.log_std = nn.Parameter(torch.log(std))

    def moment_model(self, X_cond, mask):
        model_out = self.model(X_cond, mask)
        mean = self.mean(model_out)*(1-mask)
        return torch.stack([mean, self.log_std.expand_as(X_cond)*(1-mask)], dim=0)


class VariationalConstantNormal(VariationalNormalDensity):
    def __init__(self, dim, mean=None, std=None):
        nn.Module.__init__(self)
        if mean is None:
            mean = torch.zeros(dim)
        if std is None:
            std = torch.ones(dim)
        self.mean = nn.Parameter(mean)
        self.log_std = nn.Parameter(torch.log(std))

    def moment_model(self, X_cond, mask):
        return torch.stack([self.mean*(1-mask), self.log_std*(1-mask)], dim=0)


class VariationalFullMLPNormal(VariationalFullNormalDensity):
    model_dict = MappingProxyType(_model_dict)

    def __init__(self, dim, misstype: Literal["prod", "stacked", "cat"] = "prod", **kwargs):
        nn.Module.__init__(self)
        self.dim = dim
        self.misstype = misstype
        self.model = self.model_dict[misstype](dim, **kwargs)
        model_outdim = self.model.model[-2].model[-1].out_features
        self.mean = nn.Linear(model_outdim, dim)
        self.prec_chol = nn.Linear(model_outdim, int(dim*(dim-1)/2))
        self.prec_chol_diag = nn.Linear(model_outdim, dim)

    def moment_model(self, X_cond, mask):
        model_out = self.model(X_cond, mask)
        mean = self.mean(model_out)*(1-mask)
        prec_chol = torch.zeros(*mean[..., 0].shape, self.dim, self.dim, device=next(self.parameters()).device)
        indices = torch.tril_indices(self.dim, self.dim, offset=-1)
        prec_chol[..., indices[0], indices[1]] = self.prec_chol(model_out)
        prec_chol[..., range(self.dim), range(self.dim)] = torch.exp(self.prec_chol_diag(model_out))
        return [mean, prec_chol]


class ExactNormal(VariationalNormalDensity):
    def __init__(self, mean, std):
        nn.Module.__init__(self)
        self.mean = mean
        self.log_std = std

    def moment_model(self, X_cond, mask):
        mean = self.mean(X_cond, mask)*(1-mask)
        log_std = self.log_std(X_cond, mask)*(1-mask)
        return torch.stack([mean, log_std], dim=0)


class ExactFullNormal(VariationalFullNormalDensity):
    def __init__(self, mean, chol_prec):
        nn.Module.__init__(self)
        self.mean = mean
        self.chol_prec = chol_prec
        self.dummy_parameter = torch.nn.Parameter(torch.zeros(1))

    def moment_model(self, X_cond, mask):
        mean = self.mean(X_cond, mask)*(1-mask)
        log_std = self.chol_prec(X_cond, mask)
        return [mean, log_std]


class ExactFullNormalAuto(VariationalFullNormalDensity):

    def __init__(self, mean: torch.Tensor, chol_prec: torch.Tensor):
        nn.Module.__init__(self)
        # Put into lists to stop them being registered as parameters
        self.mean = [mean]
        self.chol_Precision = [chol_prec]
        self.dummy_parameter = torch.nn.Parameter(torch.zeros(1))

    def moment_model(self, x: torch.Tensor, mask: torch.Tensor):
        mask_mat = mask.unsqueeze(-1)@(mask.unsqueeze(-2))
        mask_mat_minus = (1-mask).unsqueeze(-1)@((1-mask).unsqueeze(-2))
        chol_prec = self.chol_Precision[0].detach()
        precision = chol_prec@chol_prec.transpose(-2, -1)
        mean = self.mean[0].detach()
        # Calculate conditional Mean
        cov = torch.inverse(precision)
        subcov = cov*mask_mat+torch.eye(x.shape[-1], device=next(self.parameters()).device)*(1-mask_mat)
        x_centered = (x-mean)*mask
        mean_out = (1-mask)*(mean+(cov@torch.inverse(subcov)@(x_centered.unsqueeze(-1))).squeeze(-1))

        # Calculate conditional Cholesky Precision
        precision_out = (precision*mask_mat_minus
                         + torch.eye(x.shape[-1], device=next(self.parameters()).device)*(1-mask_mat_minus))
        precision_chol_out = torch.linalg.cholesky(precision_out)
        return [mean_out, precision_chol_out]
