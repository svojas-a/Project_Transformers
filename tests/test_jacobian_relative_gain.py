import torch
from torch import nn

from dynamics.jacobian_analysis import analyze_layer_jacobian


class _ScaleBlock(nn.Module):
    def forward(self, hidden, attn_mask):
        return hidden * 2


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList([_ScaleBlock() for _ in range(6)])


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = _Transformer()


def test_relative_gain_normalizes_input_output_activation_scale():
    model = _Model().eval()
    hidden = torch.ones(1, 2, 3)
    attention_mask = torch.ones(1, 2, dtype=torch.long)
    direction = torch.tensor([1.0, 0.0, 0.0])

    metrics = analyze_layer_jacobian(
        model=model,
        hidden_state=hidden,
        attention_mask=attention_mask,
        direction=direction,
        layer_index=0,
    )

    torch.testing.assert_close(metrics["directional_gain"], torch.tensor([2.0]))
    torch.testing.assert_close(
        metrics["input_activation_norm"],
        torch.tensor([6.0]).sqrt(),
    )
    torch.testing.assert_close(
        metrics["output_activation_norm"],
        torch.tensor([24.0]).sqrt(),
    )
    torch.testing.assert_close(metrics["relative_gain"], torch.tensor([1.0]))
