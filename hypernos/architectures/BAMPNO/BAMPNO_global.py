"""
Clone of BAMPNO.py with two modifications of the integral layer
(Boundary Adapted Multi Patch Neural Operator with global link, BAMPNO_global):

1. Orientation of the interfaces (bug fix).
   The continuity condition of BAMPNO.py averages the boundary-adapted coefficients
   of the edge (bubble) functions of two neighbouring patches assuming that the two
   patches parametrize the common edge in the same direction. If the parametrizations
   are opposite, the trace of the bubble function of degree k changes by (-1)^k, so the
   odd coefficients must be matched with a change of sign. Here the orientation of each
   interface is read from the grid file and the sign is applied.

2. Global rank-one term of the kernel (Definition of the MPNO in the paper):
       K v = K_loc v + g B sum_j beta_j (T_N v)_j = K_loc v + g B (v, h)_omega,
   with g = sum_i alpha_i phi_i, h = sum_j beta_j phi_j in Y_N (continuous piecewise
   polynomials, global basis phi_i obtained by gluing the boundary-adapted local basis),
   B in R^{d_v x d_v}. alpha, beta in R^N and B are trainable. Since T_N^{-1} is a
   bijection, parametrizing g with its expansion coefficients alpha (instead of its
   analysis coefficients gamma = T_N g) gives the same class of operators.
   (v, h)_omega = sum_m int_{hat Omega} (v o F_m)(h o F_m) omega is computed exactly from
   the Chebyshev coefficients of v, which the layer already computes, and it is divided by
   (1, 1)_omega = n_patch * pi^2 (weighted average for h = 1; the constant is absorbed in B).
   Initialization: alpha and beta are the coefficients of the constant function 1
   (gamma-bar, beta-bar of the paper); B is random, drawn from its own generator so that
   all the other weights are initialized exactly as in BAMPNO.py.

The change of basis is the same as in BAMPNO.py: the layer works with expansion
coefficients, so the Chebyshev coefficients c^T are mapped to the boundary-adapted ones
with M_1^T = Lambda^{-T} and back with M^T = Lambda^T (Lambda = M, Phi = Lambda T).
"""

import os
from functools import cache

from . import chebyshev_utilities as cheb
import mat73
import torch
import torch.nn as nn
import torch.nn.functional as F
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor
from hypernos.utilities import find_file

#########################################
# default values
#########################################
torch.set_default_dtype(torch.float32)  # default tensor dtype


#########################################
# activation function
#########################################
@jaxtyped(typechecker=beartype)
def activation(
    x: Float[Tensor, "n_samples n_patch *n d"], activation_str: str
) -> Float[Tensor, "n_samples n_patch *n d"]:
    """
    Activation function to be used within the network.
    The function is the same throughout the network.
    """
    if activation_str == "relu":
        return F.relu(x)
    elif activation_str == "gelu":
        return F.gelu(x)
    elif activation_str == "tanh":
        return F.tanh(x)
    elif activation_str == "leaky_relu":
        return F.leaky_relu(x)
    else:
        raise ValueError("Not implemented activation function")


#########################################
# MLP
#########################################
class MLP(nn.Module):
    """Shallow neural network with one hidden layer"""

    def __init__(
        self,
        problem_dim: int,
        in_channels: int,
        out_channels: int,
        mid_channels: int,
        fun_act: str,
        bias: bool = True,
        device: torch.device = torch.device("cpu"),
    ):
        super(MLP, self).__init__()
        self.problem_dim = problem_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bias = bias
        self.mlp1 = torch.nn.Linear(
            in_channels, mid_channels, bias=self.bias, device=device
        )
        self.mlp2 = torch.nn.Linear(
            mid_channels, out_channels, bias=self.bias, device=device
        )
        self.fun_act = fun_act

    @jaxtyped(typechecker=beartype)
    def forward(
        self, x: Float[Tensor, "n_samples n_patch *d_x {self.in_channels}"]
    ) -> Float[Tensor, "n_samples n_patch *d_x {self.out_channels}"]:
        x = self.mlp1(x)  # affine transformation
        x = activation(x, self.fun_act)  # activation function
        x = self.mlp2(x)  # affine transformation
        return x


#########################################
# Geometry utilities: orientation of the interfaces and global numbering
#########################################
def interface_orientation(
    grid: Tensor, continuity_condition: dict, rtol: float = 1e-4
) -> dict:
    """
    Read from the physical grid if the two patches of each interface parametrize the
    common edge in the same direction (False) or in opposite directions (True).

    grid: tensor of shape (n_patch, n_x, n_y, 2) with the physical coordinates.
    continuity_condition: {"horizontal": [[p1, p2], ...], "vertical": [[p1, p2], ...]}
        horizontal: edge x=-1 of p1 is glued to edge x=+1 of p2;
        vertical:   edge y=-1 of p1 is glued to edge y=+1 of p2.
    """
    tol = rtol * grid.abs().max().item()
    flipped = {"horizontal": [], "vertical": []}
    for kind in ["horizontal", "vertical"]:
        for p1, p2 in continuity_condition[kind]:
            if kind == "horizontal":
                e1, e2 = grid[p1, 0, :, :], grid[p2, -1, :, :]
            else:
                e1, e2 = grid[p1, :, 0, :], grid[p2, :, -1, :]
            same = (e1 - e2).abs().max().item()
            flip = (e1 - e2.flip(0)).abs().max().item()
            if same < tol:
                flipped[kind].append(False)
            elif flip < tol:
                flipped[kind].append(True)
            else:
                raise ValueError(
                    f"The {kind} interface ({p1}, {p2}) of continuity_condition does not "
                    f"match the grid (max distance {min(same, flip):.2e})."
                )
    return flipped


def global_numbering(
    n_patch: int, modes: int, continuity_condition: dict, flipped: dict
) -> tuple[Tensor, Tensor, int]:
    """
    Global numbering of the boundary-adapted basis functions of Y_N.
    Returns (index, sign, N) with index, sign of shape (n_patch, modes, modes) such that
    the local function hat phi_{k1, k2} of patch p is sign[p, k1, k2] * phi_{index[p, k1, k2]}.
    Equivalently, the local coefficients of sum_i c_i phi_i are sign * c[index].
    (Signed union-find over the local indices.)
    """
    n_nodes = n_patch * modes * modes
    parent = list(range(n_nodes))
    sgn = [1] * n_nodes  # node = sgn * parent

    def node(p, k1, k2):
        return (p * modes + k1) * modes + k2

    def find(a):
        s = 1
        while parent[a] != a:
            s *= sgn[a]
            a = parent[a]
        return a, s

    def union(a, b, s):  # function of node a = s * function of node b
        ra, sa = find(a)
        rb, sb = find(b)
        if ra == rb:
            if sa != s * sb:
                raise ValueError("Inconsistent orientation in the global numbering.")
            return
        parent[ra] = rb
        sgn[ra] = sa * s * sb

    def edge_map(k, flip):
        # local index and sign on the other side of an edge, for the index along the edge
        if not flip:
            return k, 1
        if k < 2:  # vertex functions are swapped by the reflection t -> -t
            return 1 - k, 1
        return k, (-1) ** k  # bubble functions: hat phi_k(-t) = (-1)^k hat phi_k(t)

    for (p1, p2), flip in zip(continuity_condition["horizontal"], flipped["horizontal"]):
        for k in range(modes):
            k_, s = edge_map(k, flip)
            union(node(p1, 0, k), node(p2, 1, k_), s)
    for (p1, p2), flip in zip(continuity_condition["vertical"], flipped["vertical"]):
        for k in range(modes):
            k_, s = edge_map(k, flip)
            union(node(p1, k, 0), node(p2, k_, 1), s)

    roots = {}
    index = torch.zeros(n_nodes, dtype=torch.long)
    sign = torch.zeros(n_nodes)
    for a in range(n_nodes):
        r, s = find(a)
        index[a] = roots.setdefault(r, len(roots))
        sign[a] = s
    shape = (n_patch, modes, modes)
    return index.view(shape), sign.view(shape), len(roots)


#########################################
# Chebyshev multi-patch Layer with global link
#########################################
class ChebyshevLayerGlobal(nn.Module):
    def __init__(
        self,
        n_patch: int,
        continuity_condition: dict,
        in_channels: int,
        out_channels: int,
        modes: int,
        M: Tensor,
        M_1: Tensor,
        fun_act: str,
        device: torch.device,
        zero_BC: dict = None,
        weights_norm: str = None,
        same_params: bool = False,
        flipped: dict = None,
        global_term: bool = False,
        global_index: Tensor = None,
        global_sign: Tensor = None,
        n_global: int = 0,
        global_seed: int = 0,
    ):
        """
        2D Integral layer with boundary adapted Chebyshev basis and global rank-one term.
        The arguments are the ones of ChebyshevLayer in BAMPNO.py plus:

        flipped : dict
            {"horizontal": [bool, ...], "vertical": [bool, ...]}, True if the two patches of
            the corresponding interface of continuity_condition have opposite orientation.
            If None, all the interfaces are assumed to have the same orientation (as in BAMPNO.py).

        global_term : bool
            if True, add the global rank-one term g B (v, h)_omega to the kernel.

        global_index, global_sign, n_global :
            global numbering of the boundary-adapted basis, see global_numbering().

        global_seed : int
            seed of the generator used to initialize B (it does not use the global RNG).

        n_patch : int
            number of patches

        continuity_condition : dict
            dictionary that informs the continuity condition to be applied.
            if None, no continuity condition is applied.

        in_channels : int
            input dimension (d_v in the theory)

        out_channels : int
            output dimension (d_{v+1} in the theory)

        modes : int
            number of modes

        M : torch.tensor
            Matrix for the change of basis

        M_1 : torch.tensor
            Matrix for the inverse change of basis

        weights_norm : str
            string for selecting the weights normalization to use

        fun_act : str
            string for selecting the activation function to use, needed for the weights normalization

        zero_BC: dict
            Dictionary that informs the boundary of each patch that needs to be set to zero.

        same_params : bool
            if True we use the same parameters for all the patches
        """
        super(ChebyshevLayerGlobal, self).__init__()
        self.n_patch = n_patch
        self.continuity_condition = continuity_condition
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.M = M
        self.M_1 = M_1
        self.weights_norm = weights_norm
        self.fun_act = fun_act
        self.zero_BC = zero_BC
        self.same_params = same_params

        # same parameters for all the patches
        if self.same_params:
            if self.weights_norm == "Xavier":
                self.weights = nn.init.xavier_normal_(
                    nn.Parameter(
                        torch.empty(
                            self.modes,
                            self.modes,
                            self.in_channels,
                            self.out_channels,
                        )
                    ),
                    gain=1 / (self.in_channels * self.out_channels),
                )

            elif self.weights_norm == "Kaiming":
                self.weights = torch.nn.init.kaiming_normal_(
                    nn.Parameter(
                        torch.empty(
                            self.modes,
                            self.modes,
                            self.in_channels,
                            self.out_channels,
                        )
                    ),
                    a=0,
                    mode="fan_in",
                    nonlinearity=self.fun_act,
                )

            elif self.weights_norm == None:
                self.scale = 1 / (in_channels * out_channels)
                self.weights = nn.Parameter(
                    self.scale
                    * torch.rand(
                        self.modes,
                        self.modes,
                        self.in_channels,
                        self.out_channels,
                    )
                )

            else:
                raise ValueError("weights_norm does not exist, check for typo.")

        # differents parameters in each patch
        else:
            if self.weights_norm == "Xavier":
                self.weights = nn.init.xavier_normal_(
                    nn.Parameter(
                        torch.empty(
                            self.n_patch,
                            self.modes,
                            self.modes,
                            self.in_channels,
                            self.out_channels,
                        )
                    ),
                    gain=1 / (self.in_channels * self.out_channels),
                )

            elif self.weights_norm == "Kaiming":
                self.weights = torch.nn.init.kaiming_normal_(
                    nn.Parameter(
                        torch.empty(
                            self.n_patch,
                            self.modes,
                            self.modes,
                            self.in_channels,
                            self.out_channels,
                        )
                    ),
                    a=0,
                    mode="fan_in",
                    nonlinearity=self.fun_act,
                )

            elif self.weights_norm == None:
                self.scale = 1 / (in_channels * out_channels)
                self.weights = nn.Parameter(
                    self.scale
                    * torch.rand(
                        self.n_patch,
                        self.modes,
                        self.modes,
                        self.in_channels,
                        self.out_channels,
                    )
                )

            else:
                raise ValueError("weights_norm does not exist, check for typo.")

        ## Orientation of the interfaces: sign (+1 or (-1)^k) for the bubble coefficients
        ## k = 2, ..., modes-1 of the second patch of each interface
        # (no bubble functions when modes <= 2)
        n_bubbles = max(self.modes - 2, 0)
        bubble_sign = (-1.0) ** torch.arange(2, 2 + n_bubbles)
        self.flipped = (
            flipped
            if flipped is not None
            else {
                kind: [False] * len(continuity_condition[kind])
                for kind in ["horizontal", "vertical"]
            }
        )
        for kind in ["horizontal", "vertical"]:
            signs = torch.stack(
                [
                    bubble_sign if flip else torch.ones(n_bubbles)
                    for flip in self.flipped[kind]
                ]
            ) if len(self.flipped[kind]) > 0 else torch.ones(0, n_bubbles)
            self.register_buffer(
                f"sign_{kind}", signs.view(len(self.flipped[kind]), n_bubbles, 1)
            )

        ## Global rank-one term
        self.global_term = global_term
        if self.global_term:
            self.n_global = n_global
            self.register_buffer("global_index", global_index.clone())
            self.register_buffer("global_sign", global_sign.clone())
            # coefficients of the constant function 1: ones on the vertex functions
            ones = torch.zeros(n_global)
            vertex = global_index[:, :2, :2].reshape(-1)
            assert torch.all(global_sign[:, :2, :2] == 1)
            ones[vertex] = 1.0
            self.global_alpha = nn.Parameter(ones.clone())  # g = sum_i alpha_i phi_i
            self.global_beta = nn.Parameter(ones.clone())  # h = sum_j beta_j phi_j
            gen = torch.Generator().manual_seed(global_seed)
            self.global_B = nn.Parameter(
                (1 / (in_channels * out_channels))
                * torch.rand(in_channels, out_channels, generator=gen)
            )
            # (T_k, T_k)_omega = pi for k=0 and pi/2 for k>=1, tensor product in 2D
            norms_1d = torch.full((self.modes,), torch.pi / 2)
            norms_1d[0] = torch.pi
            self.register_buffer("cheb_norms", torch.outer(norms_1d, norms_1d))
            # (1, 1)_omega = n_patch * pi^2: (v, h)_omega is divided by it, so that for h = 1
            # it is the weighted average of v, as in the averaging neural operators
            # (the normalization constant is absorbed in B)
            self.omega_measure = self.n_patch * torch.pi**2

        ## Move to device
        self.to(device)

    @jaxtyped(typechecker=beartype)
    def tensor_mul(
        self,
        input: Float[
            Tensor,
            "n_batch {self.n_patch} {self.modes} {self.modes} {self.in_channels}",
        ],
        weights: Float[
            Tensor,
            "{self.n_patch} {self.modes} {self.modes} {self.in_channels} {self.out_channels}",
        ],
    ) -> Float[
        Tensor, "n_batch {self.n_patch} {self.modes} {self.modes} {self.out_channels}"
    ]:
        """Multiplication between tensors when the parameters are different for each patch"""
        return torch.einsum("bpxyi,pxyio->bpxyo", input, weights)

    @jaxtyped(typechecker=beartype)
    def tensor_mul_same_params(
        self,
        input: Float[
            Tensor,
            "n_batch {self.n_patch} {self.modes} {self.modes} {self.in_channels}",
        ],
        weights: Float[
            Tensor, "{self.modes} {self.modes} {self.in_channels} {self.out_channels}"
        ],
    ) -> Float[
        Tensor, "n_batch {self.n_patch} {self.modes} {self.modes} {self.out_channels}"
    ]:
        """Multiplication between tensors when the parameters are equals for each patch"""
        return torch.einsum("bpxyi,xyio->bpxyo", input, weights)

    def global_contribution(
        self,
        x_cheb: Float[
            Tensor, "n_batch {self.n_patch} {self.modes} {self.modes} {self.in_channels}"
        ],
    ) -> Float[
        Tensor, "n_batch {self.n_patch} {self.modes} {self.modes} {self.out_channels}"
    ]:
        """
        Boundary-adapted coefficients of g B (v, h)_omega, where x_cheb are the Chebyshev
        coefficients of v (first modes x modes).
        """
        M = self.M[: self.modes, : self.modes]  # hat Phi = M T on the first modes
        # local boundary-adapted coefficients of h and g (continuous by construction)
        h_ba = self.global_sign * self.global_beta[self.global_index]
        g_ba = self.global_sign * self.global_alpha[self.global_index]
        # Chebyshev coefficients of h: c^T = M^T c^Phi (in both directions)
        h_cheb = torch.einsum("ia,pij,jb->pab", M, h_ba, M)
        # (v, h)_omega = sum_patches sum_k c^T_k(v) c^T_k(h) (T_k, T_k)_omega, divided by (1, 1)_omega
        vh = (
            torch.einsum("bpklc,pkl->bc", x_cheb, h_cheb * self.cheb_norms)
            / self.omega_measure
        )
        Bvh = vh @ self.global_B  # (n_batch, out_channels)
        return torch.einsum("pkl,bo->bpklo", g_ba, Bvh)

    # @jaxtyped(typechecker=beartype)
    def forward(
        self, x: Float[Tensor, "n_batch {self.n_patch} *n_x {self.in_channels}"]
    ) -> Float[Tensor, "n_batch {self.n_patch} *n_x {self.out_channels}"]:
        """
        input --> CFT --> boundary adapted + continuity --> parameters --> inverse boundary adapted --> ICFT --> output
        Total computation cost is equal to O(n log(n))

        input: torch.tensor
            the input 'x' is a tensor of shape (n_samples, n_patch, *n_x, in_channels)

        output: torch.tensor
            return a tensor of shape (n_samples, n_patch, *n_x, out_channels)
        """
        batch_size, n_x, n_y = x.shape[0], x.shape[2], x.shape[3]

        # print(
        #     "x_in",
        #     sum(abs(x[:, 0, :, -1, :] - x[:, 1, :, 0, :]).reshape(-1, 1)),
        # )
        # print(
        #     "x_in",
        #     sum(abs(x[:, 1, -1, :, :] - x[:, 2, 0, :, :]).reshape(-1, 1)),
        # )

        # CFT
        x = cheb.patched_values_to_coefficients(x)

        # Multiply relevant Cheb modes
        out_ft = torch.zeros(
            batch_size, self.n_patch, n_x, n_y, self.out_channels, device=x.device
        )
        if self.same_params:
            out_ft[:, :, : self.modes, : self.modes, :] = self.tensor_mul_same_params(
                x[:, :, : self.modes, : self.modes, :], self.weights
            )
        else:
            out_ft[:, :, : self.modes, : self.modes, :] = self.tensor_mul(
                x[:, :, : self.modes, : self.modes, :], self.weights
            )

        # Boundary adapted transform
        out_ft = cheb.patched_change_basis(out_ft, self.M_1)

        # Global rank-one term (added before boundary and continuity conditions)
        if self.global_term:
            out_ft[:, :, : self.modes, : self.modes, :] += self.global_contribution(
                x[:, :, : self.modes, : self.modes, :]
            )

        # Boundary condition
        if self.zero_BC:
            zero_vector = torch.zeros(batch_size, self.modes, self.out_channels)
            for patch in self.zero_BC:
                out_ft[:, patch, :2, :2, :] = torch.zeros(
                    batch_size, 2, 2, self.out_channels
                )
                for edge in self.zero_BC[patch]:
                    if edge == 1:  # left
                        out_ft[:, patch, 0, : self.modes, :] = zero_vector
                    elif edge == 2:  # right
                        out_ft[:, patch, 1, : self.modes, :] = zero_vector
                    elif edge == 3:  # bottom
                        out_ft[:, patch, : self.modes, 0, :] = zero_vector
                    elif edge == 4:  # top
                        out_ft[:, patch, : self.modes, 1, :] = zero_vector

        # Continuity condition (with the sign (-1)^k on the bubbles of flipped interfaces)
        for idx, (p1, p2) in enumerate(self.continuity_condition["horizontal"]):
            sign = self.sign_horizontal[idx]
            tmp = (
                out_ft[:, p1, 0, 2 : self.modes, :]
                + sign * out_ft[:, p2, 1, 2 : self.modes, :]
            ) / 2
            out_ft[:, p1, 0, 2 : self.modes, :] = tmp
            out_ft[:, p2, 1, 2 : self.modes, :] = sign * tmp

        for idx, (p1, p2) in enumerate(self.continuity_condition["vertical"]):
            sign = self.sign_vertical[idx]
            tmp = (
                out_ft[:, p1, 2 : self.modes, 0, :]
                + sign * out_ft[:, p2, 2 : self.modes, 1, :]
            ) / 2
            out_ft[:, p1, 2 : self.modes, 0, :] = tmp
            out_ft[:, p2, 2 : self.modes, 1, :] = sign * tmp

        # Inverse boundary adapted transform
        out_ft = cheb.patched_change_basis(out_ft, self.M)

        # ICFT
        out_ft = cheb.patched_coefficients_to_values(out_ft)

        return out_ft


#########################################
# Boundary Adapted Multi Patch Neural Operator (BAMPNO)
#########################################
class output_denormalizer_class(nn.Module):
    def __init__(self, output_normalizer) -> None:
        super(output_denormalizer_class, self).__init__()
        self.output_normalizer = output_normalizer

    def forward(self, x):
        return self.output_normalizer.decode(x)


class BAMPNO_global(nn.Module):
    """
    Boundary Adapted Multi Patch Neural Operator (BAMPNO) for solving PDEs in 2D,
    with the orientation of the interfaces read from the grid and the global
    rank-one term in the kernel (see the docstring of this module).
    """

    def __init__(
        self,
        problem_dim: int,
        n_patch: int,
        continuity_condition: dict,
        n_pts: int,
        grid_filename: str,
        in_dim: int,
        d_v: int,
        out_dim: int,
        L: int,
        modes: int,
        fun_act: str,
        weights_norm: str,
        zero_BC: dict = None,
        arc: str = "Classic",
        RNN: bool = False,
        same_params: bool = False,
        FFTnorm=None,
        device: torch.device = torch.device("cpu"),
        example_output_normalizer=None,
        retrain_seed: int = -1,
        fix_orientation: bool = True,
        global_term: bool = True,
        global_seed: int = 0,
    ):
        """
        The arguments are the ones of BAMPNO in BAMPNO.py plus:

        fix_orientation: bool
            if True, the orientation of each interface is read from the grid and used in the
            continuity condition (and in the global numbering); if False, all the interfaces
            are assumed to have the same orientation, as in BAMPNO.py.

        global_term: bool
            if True, each integral layer has the global rank-one term g B (v, h)_omega.

        global_seed: int
            seed for the initialization of the matrices B of the global term
            (the l-th layer uses global_seed + l).

        problem_dim : int
            dimension of the problem (1D, 2D or 3D), in this case 2D

        n_patch : int
            number of patches in the domain

        continuity_condition : dict
            dictionary that informs the continuity condition to be applied across the patches.

        grid_filename: str
            name of the file that contains the grid of the physical domain where the data is evaluated.

        n_pts : int
            number of points in the grid in each direction

        in_dim : int
            dimension of the input space

        d_v : int
            dimension of the space in the integral operator

        out_dim : int
            dimension of the output space

        L: int
            number of integral operators layers to perform

        modes : int
            equal to k_{max, i}

        fun_act: str
            string for selecting the activation function to use throughout the architecture

        weights_norm: str
            string for selecting the weights normalization --> 'Xavier' or 'Kaiming'

        zero_BC: dict
            Dictionary that informs the boundary of each patch that needs to be set to zero.
            if None, no homogeneous boundary condition is applied.

        arc: str
            string for selecting the architecture of the network --> 'Residual', 'Tran', 'Classic', 'Zongyi'

        RNN: bool
            if True we use the RNN architecture, otherwise the classic one

        same_params: bool
            if True we use the same parameters for all the patches, otherwise we use different parameters for each patch

        FFTnorm: str
            string for selecting the normalization for the FFT --> None or 'ortho'

        device: torch.device
            device for the model

        example_output_normalizer: callable
            function to normalize the output of the model

        retrain_seed: int
            seed for retraining (if is equal to -1, no retraining is performed)
        """
        super(BAMPNO_global, self).__init__()
        self.problem_dim = problem_dim
        self.n_patch = n_patch
        self.continuity_condition = continuity_condition
        self.n_pts = n_pts
        self.grid_filename = grid_filename
        self.in_dim = in_dim + self.problem_dim
        self.d_v = d_v
        self.out_dim = out_dim
        self.L = L
        self.modes = modes
        self.fun_act = fun_act
        self.weights_norm = weights_norm
        self.zero_BC = zero_BC
        self.arc = arc
        self.RNN = RNN
        self.same_params = same_params
        self.FFTnorm = FFTnorm
        self.device = device
        self.retrain_seed = retrain_seed

        self.bias = False if self.zero_BC is not None else True

        self.M = self.get_M(n_pts).to(device)
        self.M_1 = self.get_M_1(n_pts).to(device)

        ## Orientation of the interfaces and global numbering of the basis functions
        self.fix_orientation = fix_orientation
        # with modes = 1 there is one basis function per direction (no function on the other
        # side of the edges), so there is no global numbering and no global term
        self.global_term = global_term and self.modes >= 2
        self.global_seed = global_seed
        grid = self.get_grid(
            1,
            self.grid_filename,
            torch.device("cpu"),
            s=1,
            search_path=os.path.dirname(
                os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                )
            ),
        )[0]
        self.flipped = (
            interface_orientation(grid, self.continuity_condition)
            if self.fix_orientation
            else None
        )
        layer_kwargs = {"flipped": self.flipped, "global_term": self.global_term}
        if self.global_term:
            index, sign, n_global = global_numbering(
                self.n_patch,
                self.modes,
                self.continuity_condition,
                (
                    self.flipped
                    if self.flipped is not None
                    else {
                        kind: [False] * len(self.continuity_condition[kind])
                        for kind in ["horizontal", "vertical"]
                    }
                ),
            )
            layer_kwargs.update(
                {"global_index": index, "global_sign": sign, "n_global": n_global}
            )
        self._layer_kwargs = layer_kwargs
        self._n_layers_built = 0

        self.output_denormalizer = (
            nn.Identity()
            if example_output_normalizer is None
            else output_denormalizer_class(example_output_normalizer)
        )

        assert self.problem_dim == 2

        ## Lifting
        # self.p = torch.nn.Linear(self.in_dim, self.d_v, bias=self.bias)
        self.p = MLP(
            self.problem_dim,
            self.in_dim,
            self.d_v,
            128,
            self.fun_act,
            self.bias,
            self.device,
        )

        ## Integral layer
        if self.arc == "Tran":  # residual form
            if self.RNN:
                self.ws1 = torch.nn.Linear(self.d_v, self.d_v, bias=self.bias)
                self.ws2 = torch.nn.Linear(self.d_v, self.d_v, bias=self.bias)
                self.integrals = self._new_layer(
                    self.n_patch,
                    self.continuity_condition,
                    self.d_v,
                    self.d_v,
                    self.modes,
                    self.M,
                    self.M_1,
                    self.fun_act,
                    self.device,
                    self.zero_BC,
                    self.weights_norm,
                    self.same_params,
                )
            else:
                self.ws1 = nn.ModuleList(
                    [
                        torch.nn.Linear(self.d_v, self.d_v, bias=self.bias)
                        for _ in range(self.L)
                    ]
                )
                self.ws2 = nn.ModuleList(
                    [
                        torch.nn.Linear(self.d_v, self.d_v, bias=self.bias)
                        for _ in range(self.L)
                    ]
                )

                self.integrals = nn.ModuleList(
                    [
                        self._new_layer(
                            self.n_patch,
                            self.continuity_condition,
                            self.d_v,
                            self.d_v,
                            self.modes,
                            self.M,
                            self.M_1,
                            self.fun_act,
                            self.device,
                            self.zero_BC,
                            self.weights_norm,
                            self.same_params,
                        )
                        for _ in range(self.L)
                    ]
                )

        elif self.arc == "Zongyi":
            if self.RNN:
                self.ws = torch.nn.Linear(self.d_v, self.d_v, bias=self.bias)
                self.mlps = MLP(
                    self.problem_dim,
                    self.d_v,
                    self.d_v,
                    self.d_v,
                    self.fun_act,
                    self.bias,
                    self.deivce,
                )
                self.integrals = self._new_layer(
                    self.n_patch,
                    self.continuity_condition,
                    self.d_v,
                    self.d_v,
                    self.modes,
                    self.M,
                    self.M_1,
                    self.fun_act,
                    self.device,
                    self.zero_BC,
                    self.weights_norm,
                    self.same_params,
                )

            else:
                self.ws = nn.ModuleList(
                    [
                        torch.nn.Linear(self.d_v, self.d_v, bias=self.bias)
                        for _ in range(self.L)
                    ]
                )

                self.mlps = nn.ModuleList(
                    [
                        MLP(
                            self.problem_dim,
                            self.d_v,
                            self.d_v,
                            self.d_v,
                            self.fun_act,
                            self.bias,
                            self.device,
                        )
                        for _ in range(self.L)
                    ]
                )
                self.integrals = nn.ModuleList(
                    [
                        self._new_layer(
                            self.n_patch,
                            self.continuity_condition,
                            self.d_v,
                            self.d_v,
                            self.modes,
                            self.M,
                            self.M_1,
                            self.fun_act,
                            self.device,
                            self.zero_BC,
                            self.weights_norm,
                            self.same_params,
                        )
                        for _ in range(self.L)
                    ]
                )

        elif self.arc == "Classic" or self.arc == "Residual":
            if self.RNN:
                self.ws = torch.nn.Linear(self.d_v, self.d_v, bias=self.bias)
                self.integrals = self._new_layer(
                    self.n_patch,
                    self.continuity_condition,
                    self.d_v,
                    self.d_v,
                    self.modes,
                    self.M,
                    self.M_1,
                    self.fun_act,
                    self.device,
                    self.zero_BC,
                    self.weights_norm,
                    self.same_params,
                )

            else:
                self.ws = nn.ModuleList(
                    [
                        nn.Linear(self.d_v, self.d_v, bias=self.bias)
                        for _ in range(self.L)
                    ]
                )

                self.integrals = nn.ModuleList(
                    [
                        self._new_layer(
                            self.n_patch,
                            self.continuity_condition,
                            self.d_v,
                            self.d_v,
                            self.modes,
                            self.M,
                            self.M_1,
                            self.fun_act,
                            self.device,
                            self.zero_BC,
                            self.weights_norm,
                            self.same_params,
                        )
                        for _ in range(self.L)
                    ]
                )

        ## Projection
        # self.q = torch.nn.Linear(self.d_v, self.out_dim, bias=self.bias)
        self.q = MLP(
            self.problem_dim,
            self.d_v,
            self.out_dim,
            128,
            self.fun_act,
            self.bias,
            self.device,
        )

        ## Move to device
        self.to(self.device)

        if hasattr(torch, "compile") and torch.__version__ >= "2.0.0":
            self._enable_compilation()

    def _new_layer(self, *args):
        """ChebyshevLayerGlobal with the geometry information; the l-th layer uses global_seed + l"""
        layer = ChebyshevLayerGlobal(
            *args, **self._layer_kwargs, global_seed=self.global_seed + self._n_layers_built
        )
        self._n_layers_built += 1
        return layer

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[Tensor, "n_batch {self.n_patch} *n_x {self.in_dim-self.problem_dim}"],
    ) -> Float[Tensor, "n_batch {self.n_patch} *n_x {self.out_dim}"]:
        # x = x.to(self.device)

        ## Grid and initialization
        grid = self.get_grid(
            x.size(0),
            self.grid_filename,
            x.device,
            s=1,
            search_path=os.path.dirname(
                os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                )
            ),
        )
        x = torch.cat(
            (grid, x), dim=-1
        )  # concatenate last dimension --> (n_samples)*(n_patch)*(*n_x)*(in_dim+problem_dim)

        ## Perform lifting operator P
        x = self.p(x)  # shape = (n_samples)*(n_patch)*(*n_x)*(d_v)

        ## Integral Layers
        for i in range(self.L):
            if self.arc == "Tran":
                if self.RNN:
                    x_1 = self.integrals(x)
                    x_1 = activation(self.ws1(x_1), self.fun_act)
                    x_1 = self.ws2(x_1)
                else:
                    x_1 = self.integrals[i](x)
                    x_1 = activation(self.ws1[i](x_1), self.fun_act)
                    x_1 = self.ws2[i](x_1)
                x_1 = activation(x_1, self.fun_act)  # (?)
                x = x + x_1

            elif self.arc == "Classic":
                if self.RNN:
                    x1 = self.integrals(x)
                    x2 = self.ws(x)
                else:
                    x1 = self.integrals[i](x)
                    x2 = self.ws[i](x)
                x = x1 + x2
                if i < self.L - 1:
                    x = activation(x, self.fun_act)

            elif self.arc == "Zongyi":
                if self.RNN:
                    x1 = self.integrals(x)
                    x1 = self.mlps(x1)
                    x2 = self.ws(x)
                else:
                    x1 = self.integrals[i](x)
                    x1 = self.mlps[i](x1)
                    x2 = self.ws[i](x)
                x = x1 + x2
                if i < self.L - 1:
                    x = activation(x, self.fun_act)

            elif self.arc == "Residual":
                if self.RNN:
                    x1 = self.integrals(x)
                    x2 = self.ws(x)
                else:
                    x2 = self.integrals[i](x)
                    x1 = self.ws[i](x)
                if i < self.L - 1:
                    x = x + activation(x1 + x2, self.fun_act)

        return self.output_denormalizer(
            self.q(x)
        )  # shape --> (n_samples)*(n_patch)*(*n_x)*(out_dim)

    @cache
    def get_grid(
        self,
        batch_size: int,
        grid_filename: str,
        device: torch.device,
        s: int = 1,
        search_path: str = "/",
    ) -> Float[Tensor, "{batch_size} {self.n_patch} *n_x {self.problem_dim}"]:
        """
        Function to get the grid of the physical domain where the data is evaluated.

        batch_size: int
            batch_size is the number of samples in the batch.
        grid_filename: str
            grid_filename is the name of the file that contains the grid of the physical domain where the data is evaluated.
        """
        grid_path = find_file(grid_filename, search_path)
        reader = mat73.loadmat(grid_path)
        X_phys = torch.from_numpy(reader["X_phys"]).type(torch.float32)
        Y_phys = torch.from_numpy(reader["Y_phys"]).type(torch.float32)
        X_phys = X_phys[:, ::s, ::s]
        Y_phys = Y_phys[:, ::s, ::s]

        n_patch = X_phys.shape[0]
        n_x = X_phys.shape[1]
        n_y = X_phys.shape[2]

        assert X_phys.shape == Y_phys.shape, "X and Y must have the same shape"
        assert (
            n_patch == self.n_patch
        ), "n_patch must be the same in the model and in the data"

        X_phys = X_phys.reshape(1, n_patch, n_x, n_y, 1).repeat(
            [batch_size, 1, 1, 1, 1]
        )
        Y_phys = Y_phys.reshape(1, n_patch, n_x, n_y, 1).repeat(
            [batch_size, 1, 1, 1, 1]
        )
        return torch.cat((X_phys, Y_phys), dim=-1).to(
            device
        )  # shape = (batch_size)*(n_patch)*(*n_x)*(problem_dim)

    @cache
    def get_M(self, n: int) -> Float[Tensor, "{self.modes} {self.modes}"]:
        """
        Function to get the matrix for the change of basis, B = M*T.
        n: int
            n is the dimension of the matrix.
        """
        M = torch.eye(n)
        M[0, 0] = 1 / 2
        M[0, 1] = -1 / 2
        M[1, 0] = 1 / 2
        M[1, 1] = 1 / 2
        for i in range(2, n):
            if i % 2 == 0:
                M[i, 0] = -1
            else:
                M[i, 1] = -1
        return M

    @cache
    def get_M_1(self, n: int) -> Float[Tensor, "{self.modes} {self.modes}"]:
        """
        Function to get the inverse of the matrix for the change of basis, T = M_1*B.
        n: int
            n is the dimension of the matrix.
        """
        M_1 = torch.eye(n)
        M_1[0, 1] = 1
        M_1[1, 0] = -1
        for i in range(2, n):
            if i % 2 == 0:
                M_1[i, 0] = 1
                M_1[i, 1] = 1
            else:
                M_1[i, 0] = -1
                M_1[i, 1] = 1
        return M_1

    def _enable_compilation(self) -> None:
        """Enable PyTorch 2.0+ compilation for performance if available."""
        try:
            # This is a PyTorch 2.0+ feature
            self = torch.compile(self)
            print("PyTorch compilation enabled for better performance")
        except Exception as e:
            print(f"Could not enable PyTorch compilation: {e}")
