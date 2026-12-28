import pytest
import torch
from torch import nn

import train
from dual_attentions_residuals import residual_blocks as rb
from dual_attentions_residuals.config import ExperimentConfig


@pytest.mark.parametrize(
    "variant,attres_count,dual_count",
    [("attention_residual_block", 5, 0), ("dual_attention_residual_block", 0, 19)],
)
def test_residual_gradient_and_tp_debug_use_the_same_parameters(
    variant, attres_count, dual_count, monkeypatch, capsys
):
    cfg = ExperimentConfig()
    cfg.model.variant = variant
    cfg.model.hidden_size = 8
    cfg.model.hyper_conn_attres_separate_k_proj = True
    cfg.train.bf16 = False
    layers = [nn.Identity()]
    model = nn.Module()
    model.module = nn.Module()
    if variant == "attention_residual_block":
        block = rb.AttentionResidualBlock(cfg, layers)
        output = rb.AttentionResidualOutputAggregation(cfg)
    else:
        block = rb.DualAttentionResidualBlock(cfg, layers, layer_index=0)
        output = rb.DualAttentionResidualOutputAggregation(cfg)
    model.module.blocks = nn.ModuleList([block])
    model.module.output_aggregation = output
    for param in model.parameters():
        param.main_grad = torch.ones_like(param)

    monkeypatch.setenv("MEGATRON_GRAD_DEBUG", "1")
    train.print_grad_debug(model, None, 0)
    log = capsys.readouterr().out
    assert f"attres_proj:n={attres_count},main={attres_count}," in log
    assert f"dual_mix:n={dual_count},main={dual_count}," in log
    assert "transformer:n=0," in log

    monkeypatch.setenv("MEGATRON_DUAL_TP_DEBUG", "1")
    monkeypatch.setattr(train, "_tp_debug_info", lambda: (0, 2, None, 0))
    train.print_dual_tp_debug(model, 0, "test", include_grads=True)
    count = attres_count + dual_count
    assert f"params={count} grads={count} " in capsys.readouterr().out


def test_update_debug_samples_current_groups_without_partial_name_matches(monkeypatch, capsys):
    model = nn.Module()
    model.attn_qs_cache = nn.Linear(2, 2, bias=False)
    model.mlp_states_cache = nn.Linear(2, 2, bias=False)
    model.output_layer_norm = nn.LayerNorm(2)
    model.embedding = nn.Embedding(3, 2)
    model.mlp = nn.ModuleList([nn.Linear(2, 2) for _ in range(4)])
    model.attn_qs = nn.ParameterList([nn.Parameter(torch.ones(2))])
    model.output_layer = nn.Linear(2, 2, bias=False)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    monkeypatch.setenv("MEGATRON_GRAD_DEBUG", "1")
    train.print_grad_debug(model, None, 0)
    log = capsys.readouterr().out
    counts = {"all": 15, "embed": 1, "output": 1, "attres_proj": 1, "dual_mix": 0, "transformer": 8}
    for group, count in counts.items():
        assert f"{group}:n={count}," in log
    assert "attres_proj:n=1,main=0,norm=1.414e+00,max=1.000e+00" in log

    samples = train.capture_update_debug(model)
    names = {name for name, _, _ in samples}
    assert {"embedding.weight", "output_layer.weight", "attn_qs.0"} <= names
    assert any(name.startswith("mlp.") for name in names)
    assert not any("cache" in name or "output_layer_norm" in name for name in names)
    assert len(samples) <= 6

    with torch.no_grad():
        model.attn_qs[0].add_(1)
    train.print_update_debug(0, samples)
    assert "attn_qs.0:mean=1.000e+00,max=1.000e+00" in capsys.readouterr().out
