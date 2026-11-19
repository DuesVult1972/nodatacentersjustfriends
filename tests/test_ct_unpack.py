"""compressed-tensors int4 reader: pack the way the format's spec does (value+8,
element i at bit 4*i of a 32-bit word, along the input dim), read it back."""
import tempfile

import torch
from safetensors.torch import save_file


def pack4(codes: torch.Tensor) -> torch.Tensor:
    v = (codes.to(torch.int64) + 8).reshape(codes.shape[0], -1, 8)
    word = sum(v[..., i] << (4 * i) for i in range(8))
    return (word - ((word >> 31) << 32)).to(torch.int32)      # as signed int32


def test_ct_unpack_exact():
    from mesh.qwen3 import ShardReader

    torch.manual_seed(1)
    codes = torch.randint(-8, 8, (96, 256), dtype=torch.int8)
    scale = (torch.rand(96, 2) + 0.1).to(torch.bfloat16)
    d = tempfile.mkdtemp()
    save_file({"x.weight_packed": pack4(codes), "x.weight_scale": scale,
               "x.weight_shape": torch.tensor([96, 256])}, d + "/model.safetensors")
    got = ShardReader(d).get("x.weight")
    want = codes.float() * scale.float().repeat_interleave(128, 1)
    assert torch.equal(got, want), float((got - want).abs().max())


if __name__ == "__main__":
    test_ct_unpack_exact()
    print("PASS ct unpack")
