from abc import abstractmethod
import numpy as np
import torch
from torch import nn
from types import MappingProxyType
from typing import Union, Callable, Literal

# from types import MappingProxyType
import sys
from scipy.stats import truncnorm

sys.path.append("..")
# from models.base import fc_nn  # noqa: E402
from .variational_models import (  # noqa: E402
    VariationalDensity,
    _model_dict,
    NormalImputer,
)
from ...utils import data as utils  # noqa: E402

TensorFunc = Callable[[torch.Tensor], torch.Tensor]


class TruncNormalImputer(NormalImputer):
    def __init__(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        boundary_func: Union[TensorFunc, None] = None,
        lowers: Union[torch.Tensor, None] = None,
        uppers: Union[torch.Tensor, None] = None,
        separate_boundary: bool = True,
        sampling_factor: int = 10,
        std_increase: float = 0.
    ):
        super().__init__(mean, std)
        self.separate_boundary = separate_boundary
        self.sampling_factor = sampling_factor
        self.std_increase = std_increase
        self.std_lb = None
        if boundary_func is not None:
            self.trunctype = "func"
            if self.separate_boundary and not isinstance(boundary_func, list):
                boundary_func = [boundary_func] * self.dim
            self.boundary_func = boundary_func
            self.normalised = False
        elif (lowers is not None) and (uppers is not None):
            self.trunctype = "bounds"
            self.lowers = lowers
            self.uppers = uppers
            self.separate_boundary = True
        else:
            raise ValueError(
                "Either boundary_func or lowers and uppers must be provided"
            )

    def impute_sample(
        self,
        X_cond: torch.Tensor,
        mask: torch.Tensor,
        ncopies=10,
        sample: Union[torch.Tensor, None] = None,
        return_all=False,
    ) -> torch.Tensor:
        """Impute samples from the conditional distribution.
           This is NOT valid if you want to backprop through the imputation.

        Args:
            X_cond (torch.Tensor): Data to condition on
            mask (torch.Tensor): Points in data to condition on (1 for conditioning, 0 for points to impute)
            ncopies (int, optional): Number of imputation per sample. Defaults to 10.
            sample (torch.Tensor, optional): A sample to impute with. Defaults to None.

        Returns:
            torch.Tensor: The imputed sample.
        """
        # If imputing sample is provided, use it
        if sample is not None:
            X_miss = sample.to(X_cond.device)
            X_imputed = X_cond * mask + X_miss * (1 - mask)
            return X_imputed

        # Otherwise generate imputing sample
        # Get moments
        mean = self.mean
        std = torch.exp(self.log_std)
        if self.std_lb is not None:
            std = torch.clamp(std, min=self.std_lb)
        X_shape = X_cond.shape
        mean = mean.expand_as(X_cond)
        std = std.expand_as(X_cond)

        # If using bound use scipy truncnorm to sample
        if self.trunctype == "bounds":
            lower_bounds = (self.lowers - mean) / std
            upper_bounds = (self.uppers - mean) / std
            lower_bounds = torch.where(mask == 0.0, lower_bounds, -torch.inf)
            upper_bounds = torch.where(mask == 0.0, upper_bounds, torch.inf)

            # Flatten for scipy
            lower_bounds = lower_bounds.reshape(-1)
            upper_bounds = upper_bounds.reshape(-1)
            mean = mean.reshape(-1)
            std = std.reshape(-1)
            X_cond = X_cond.reshape(-1)

            if not torch.all(std > 0.0001):
                print("std too small")
            sample = truncnorm.rvs(
                a=lower_bounds,
                b=upper_bounds,
                loc=mean,
                scale=std,
                size=(ncopies, X_cond.shape[0]),
            )
            X_miss = torch.tensor(sample, device=X_cond.device, dtype=X_cond.dtype)
            X_miss = X_miss.reshape(ncopies, *X_shape)
            mean = mean.view(*X_shape)
            std = std.view(*X_shape)
            X_cond = X_cond.view(*X_shape)
            X_imputed = X_cond * mask + X_miss * (1 - mask)
            return X_imputed

        # Otherwise sample from a normal and use rejection sampling
        # If separate boundary loop over each coordinate as well
        if self.separate_boundary:
            mean = mean.reshape(-1)
            std = std.reshape(-1)
            X_cond = X_cond.reshape(-1)
            mask_flat = mask.reshape(-1).bool()
            # Filter to only points that are not conditioned on
        # Otherwise loop over each sample
        else:
            mean = mean.reshape(-1, X_shape[-1])
            std = std.reshape(-1, X_shape[-1])
            X_cond = X_cond.reshape(-1, X_shape[-1])
            mask = mask.reshape(-1, X_shape[-1])
        X_imp_list = []
        imp_rep_list = []
        for i in range(X_cond.shape[0]):
            if self.separate_boundary and mask_flat[i]:
                X_imp_list.append(X_cond[i].repeat(ncopies))
                imp_rep_list.append(0)
                continue
            # Set up dim counter
            dim_int = i % X_shape[-1]
            suff_sample_flag = False
            repeat_counter = 0
            std_increaser = 0

            while not suff_sample_flag:

                if self.separate_boundary:
                    initial_sample = torch.randn(
                        self.sampling_factor * ncopies, device=X_cond.device
                    )
                else:
                    initial_sample = torch.randn(
                        self.sampling_factor * ncopies,
                        *X_cond[0].shape,
                        device=X_cond.device
                    )
                X_miss_temp = mean[i] + initial_sample * (std[i]+std_increaser)
                if self.separate_boundary:
                    X_imp_temp = X_miss_temp
                    X_imp_temp = X_imp_temp[self.boundary_func[dim_int](X_imp_temp)]
                else:
                    X_imp_temp = X_cond[i] * mask[i] + X_miss_temp * (1 - mask[i])
                    X_imp_temp = X_imp_temp[self.boundary_func(X_imp_temp)]
                X_imp_temp = X_imp_temp[:ncopies]
                suff_sample_flag = X_imp_temp.shape[0] == ncopies

                # Increase counter and standard deviation
                repeat_counter += 1
                std_increaser += self.std_increase

                if repeat_counter > 100:
                    print("Too many imputing repeat")
                    raise IndexError
            X_imp_list.append(X_imp_temp)
            imp_rep_list.append(repeat_counter)
        X_imputed = torch.stack(X_imp_list, dim=1)
        imp_reps = torch.tensor(imp_rep_list)

        # Unflatten separate trunc
        X_imputed = X_imputed.reshape(ncopies, *X_shape)
        X_cond = X_cond.reshape(*X_shape)
        mean = mean.reshape(*X_shape)
        std = std.reshape(*X_shape)
        mask = mask.reshape(*X_shape)
        if self.separate_boundary:
            imp_reps = imp_reps.reshape(*X_shape)
        else:
            imp_reps = imp_reps.reshape(*X_shape[:-1])
        if not return_all:
            return X_imputed
        else:
            return (X_imputed, imp_reps)


class VariationalTruncNormalDensity(VariationalDensity):
    @abstractmethod
    def __init__(
        self, dim: int, boundary_func: Union[TensorFunc, None] = None,
        lowers: Union[torch.Tensor, None] = None, uppers: Union[torch.Tensor, None] = None,
        separate_boundary: bool = True, sampling_factor: int = 10,
        std_lb: Union[float, None] = None, std_increase: float = 0., normalised: bool = False
    ):
        nn.Module.__init__(self)
        self.dim = dim
        self.separate_boundary = separate_boundary
        self.sampling_factor = sampling_factor
        self.std_lb = std_lb
        self.std_increase = std_increase
        if boundary_func is not None:
            self.trunctype = "func"
            if self.separate_boundary and not isinstance(boundary_func, list):
                boundary_func = [boundary_func] * dim
            self.boundary_func = boundary_func
            self.normalised = False
        elif (lowers is not None) and (uppers is not None):
            self.trunctype = "bounds"
            self.lowers = lowers
            self.uppers = uppers
            self.separate_boundary = True
            self.normalised = normalised
        else:
            raise ValueError(
                "Either boundary_func or lowers and uppers must be provided"
            )
        self.mean: torch.Tensor
        self.log_std: torch.Tensor

    def log_prob(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Provide conditional Log density

        Args:
            X (torch.Tensor): Tnsor containing all x values (both conditioning and evaluation)
            mask (torch.Tensor): mask indicating wheter to condition or not (1 for conditioning, 0 for evaluation)

        Returns:
            torch.Tensor: The conditional log density for each sample
        """
        miss_dims = torch.sum(1 - mask, dim=-1)
        mean = self.mean
        log_std = self.log_std

        if self.std_lb is not None:
            log_std = torch.clamp(log_std, min=np.log(self.std_lb))
        mahalanobis = (X - mean) ** 2 * torch.exp(-2.0 * log_std)
        e = -0.5 * torch.sum((1 - mask) * (mahalanobis), dim=-1)
        reg = torch.sum(-log_std * (1 - mask), dim=-1)
        c = np.log(2 * np.pi) * miss_dims * -0.5
        # If possible adjust for truncation
        if not self.normalised:
            return e + reg + c
        else:
            lower_prob = utils.torch_normcdf((self.lowers - mean) / torch.exp(log_std))
            upper_prob = utils.torch_normcdf((self.uppers - mean) / torch.exp(log_std))
            in_trunc_prob = torch.prod(upper_prob - lower_prob, dim=-1)
            return e + reg + c - torch.log(in_trunc_prob)

    impute_sample = TruncNormalImputer.impute_sample


class VariationalMLPTruncNormalDensity(VariationalTruncNormalDensity):
    model_dict = MappingProxyType(_model_dict)

    def __init__(
        self, dim, boundary_func: Union[TensorFunc, None] = None,
        lowers: torch.Tensor = None, uppers: torch.Tensor = None,
        separate_boundary=False, sampling_factor=10,
        std_lb=None, std_increase: float = 0., normalised=False, misstype: Literal["prod", "stacked", "cat"] = "prod",
        **kwargs
    ):
        super().__init__(
            dim, boundary_func, lowers, uppers, separate_boundary, sampling_factor,
            std_lb, std_increase, normalised,
        )
        self.misstype = misstype
        self.model = self.model_dict[misstype](dim, **kwargs)
        model_outdim = self.model.model[-2].model[-1].out_features
        self.mean_layer = nn.Linear(model_outdim, dim)
        self.log_std_layer = nn.Linear(model_outdim, dim)

    def moment_model(self, X_cond, mask):
        model_out = self.model(X_cond, mask)
        mean = self.mean_layer(model_out) * (1 - mask)
        log_std = self.log_std_layer(model_out) * (1 - mask)
        return (mean, log_std)

    def log_prob(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        self.mean, self.log_std = self.moment_model(X, mask)
        return super().log_prob(X, mask)

    def impute_sample(self, X: torch.Tensor, mask: torch.Tensor, ncopies: int,
                      sample=None, return_all=False) -> torch.Tensor:
        self.mean, self.log_std = self.moment_model(X, mask)
        return super().impute_sample(X, mask, ncopies, sample, return_all)


class VariationalMLPTruncConstVarNormal(VariationalTruncNormalDensity):
    model_dict = MappingProxyType(_model_dict)

    def __init__(
            self, dim, boundary_func: Union[TensorFunc, None] = None,
            lowers: torch.Tensor = None, uppers: torch.Tensor = None,
            separate_boundary=False, sampling_factor=10, std_lb=None,
            std_increase: float = 0., normalised=False, misstype: Literal["prod", "stacked", "cat"] = "prod",
            std=None, **kwargs):

        super().__init__(dim, boundary_func, lowers, uppers, separate_boundary,
                         sampling_factor, std_lb, std_increase, normalised)

        self.misstype = misstype
        self.model = self.model_dict[misstype](dim, **kwargs)
        model_outdim = self.model.model[-2].model[-1].out_features
        self.mean_layer = nn.Linear(model_outdim, dim)
        if std is None:
            std = torch.exp(torch.randn(dim) / 10)
        self.log_std = nn.Parameter(torch.log(std))

    def moment_model(self, X_cond, mask):
        model_out = self.model(X_cond, mask)
        mean = self.mean_layer(model_out) * (1 - mask)
        return mean

    def log_prob(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        self.mean = self.moment_model(X, mask)
        return super().log_prob(X, mask)

    def impute_sample(self, X: torch.Tensor, mask: torch.Tensor, ncopies: int,
                      sample=None, return_all=False) -> torch.Tensor:
        self.mean = self.moment_model(X, mask)
        return super().impute_sample(X, mask, ncopies, sample, return_all)


class VariationalTruncConstantNormal(VariationalTruncNormalDensity):
    def __init__(
        self, dim, boundary_func: Union[TensorFunc, None] = None, lowers: torch.Tensor = None,
        uppers: torch.Tensor = None, separate_boundary=False, sampling_factor=10,
        std_lb=None, std_increase: float = 0., normalised=False, mean=None, std=None,
    ):
        super().__init__(
            dim, boundary_func, lowers, uppers, separate_boundary, sampling_factor,
            std_lb, std_increase, normalised
        )
        if mean is None:
            mean = torch.zeros(dim)
        if std is None:
            std = torch.ones(dim)
        self.mean = nn.Parameter(mean)
        self.log_std = nn.Parameter(torch.log(std))


class VariationalUnif(VariationalDensity):
    def __init__(self, dim, lowers, uppers):
        super().__init__()
        self.dim = dim
        if type(lowers) is int:
            lowers = torch.tensor([lowers])
        if type(uppers) is int:
            uppers = torch.tensor([uppers])
        self.lowers = lowers
        self.uppers = uppers
        self.widths = uppers - lowers
        self.dummyparam = nn.Parameter(torch.zeros(1))

    def forward(self, X, mask):
        return torch.prod((1 - mask) / self.widths + mask, dim=-1)

    def impute_sample(self, X_cond, mask, ncopies, sample: Union[None, torch.Tensor] = None,
                      return_all=False, **kwargs) -> torch.Tensor:
        if sample is not None:
            X_miss = sample.to(X_cond.device)
        else:
            X_miss = torch.rand(ncopies, *X_cond.shape, device=X_cond.device)
            X_miss = self.lowers + X_miss * self.widths
        X_imputed = X_cond * mask + X_miss * (1 - mask)
        if not return_all:
            return X_imputed
        else:
            return X_imputed, None
