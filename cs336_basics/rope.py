import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
        self,
        d_k: int,
        max_seq_len: int,
        theta: float,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ):
        """
        Construct the RoPE module and create buffers if needed.

        Parameters:
            - d_k: int dimension of query and key vectors
            - max_seq_len: int Maximum sequence length that will be inputted
            - theta: float Theta value for the RoPE

        Note: `dtype` is accepted for signature uniformity across model modules, but the precomputed
        `cos`/`sin` buffers are deliberately kept in float32. RoPE is precision-sensitive and its forward
        is dtype-transparent (it casts to float32 internally and returns in the input dtype).
        Tables are computed in float64 on CPU before transfer so backends (e.g., MPS) do not require float64 support.
        """
        super().__init__()

        assert d_k % 2 == 0, "RoPE requires even d_k"

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # Precompute the angles (max_seq_len, d_k/2): position i, pair k (0-indexed) has angle i / theta^(2k / d_k)
        positions = torch.arange(max_seq_len, dtype=torch.float64, device="cpu")
        inv_freq = theta ** (-torch.arange(0, d_k, 2, dtype=torch.float64, device="cpu") / d_k)
        angles = torch.outer(positions, inv_freq)
        # Register as non-persistent buffers so that they are not saved in the state_dict but still move to the correct device with .to()
        self.register_buffer("cos", torch.cos(angles).to(device=device, dtype=torch.float32), persistent=False)
        self.register_buffer("sin", torch.sin(angles).to(device=device, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape.
        Note that you should tolerate x with an arbitrary number of batch dimensions. You should
        assume that the token positions are a tensor of shape (..., seq_len) specifying the token
        positions of x along the sequence dimension.
        You should use the token positions to slice your (possibly precomputed) cos and sin tensors
        along the sequence dimension.
        """
        # Check that d_k matches
        assert x.shape[-1] == self.d_k, "Input tensor last dimension must match d_k"
        # Check that the input tensors have compatible shapes
        x_seq_len = x.shape[-2]
        token_positions_seq_len = token_positions.shape[-1]
        assert x_seq_len == token_positions_seq_len, (
            "Input tensor and token positions must have the same sequence length"
        )
        # Slice the precomputed (float32) cos/sin based on token positions: (..., seq_len, d_k/2).
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        # Insert singleton dims (e.g. the heads dim) until they broadcast against x[..., 0::2]
        while cos.dim() < x.dim():
            cos = cos.unsqueeze(-3)
            sin = sin.unsqueeze(-3)

        # Apply the rotation as elementwise ops (a 2x2 rotation per pair of features):
        # (x1, x2) -> (x1 cos - x2 sin, x1 sin + x2 cos). The float32 cos/sin buffers promote a
        # bfloat16 x to float32 inside the multiplications, and autocast is disabled as a guard so
        # the computation stays in float32. The result is returned in x's dtype so the network's
        # dtype stream stays consistent.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
            x_rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

        return x_rotated.type_as(x)
