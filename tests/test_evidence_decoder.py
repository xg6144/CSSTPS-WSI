import torch

from pmf.evidence_decoder import QueryEvidenceDecoder, WeakPatchTeacher, bernoulli_kl, evidence_rank_loss
from pmf.model import PMFConfig
from pmf.prediction import ConditionalFeaturePredictor
from pmf.utility import UtilityAttentionClassifier


def test_diagnostic_gradient_reaches_mean_head_and_query_layers_with_frozen_teacher():
    torch.manual_seed(19)
    config = PMFConfig(low_dim=12, high_dim=12, hidden_dim=16, num_heads=4,
                       num_latents=4, context_layers=1, query_layers=1)
    decoder = QueryEvidenceDecoder(ConditionalFeaturePredictor(config=config).requires_grad_(False))
    teacher = WeakPatchTeacher(UtilityAttentionClassifier(12, 8, 4))
    prediction = decoder(torch.randn(1, 7, 16), torch.randn(1, 4, 16), torch.randn(1, 7, 12))
    target = torch.linspace(-3., 3., 7)[None]
    loss = bernoulli_kl(teacher(prediction), target).mean()
    loss.backward()
    assert decoder.mean_head[-1].weight.grad.abs().sum() > 0
    assert sum(p.grad.abs().sum() for p in decoder.query_layers.parameters() if p.grad is not None) > 0
    assert all(p.grad is None for p in teacher.parameters())


def test_semantic_rank_is_shift_invariant_and_kl_has_zero_identity_loss():
    teacher = torch.tensor([[-3., -1., 0., 1., 3.]])
    shifted = (teacher * .3 + 2.).requires_grad_()
    a = evidence_rank_loss(shifted, teacher)
    b = evidence_rank_loss(shifted + 5., teacher)
    torch.testing.assert_close(a, b)
    assert a.item() > 0
    a.backward()
    assert shifted.grad.abs().sum() > 0
    torch.testing.assert_close(bernoulli_kl(teacher, teacher), torch.zeros_like(teacher), atol=0, rtol=0)
