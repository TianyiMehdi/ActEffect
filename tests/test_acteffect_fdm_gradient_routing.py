import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from starVLA.model.framework.VLM4A.ActEffect import ActEffect, _compute_fdm_loss


class TinyFDM(nn.Module):
    def __init__(self, token_dim=4, action_horizon=2, action_dim=2):
        super().__init__()
        self.token_projection = nn.Linear(token_dim, token_dim, bias=False)
        self.action_projection = nn.Linear(action_horizon * action_dim, token_dim, bias=False)

    def forward(self, current_tokens, actions, *, patch_indices=None, horizon_indices=None):
        del patch_indices, horizon_indices
        return self.token_projection(current_tokens) + self.action_projection(actions.flatten(1)).unsqueeze(1)


class TinyActEffect:
    def __init__(self, wm_weight=1.0, ccr_weight=1.0):
        self.fdm_enabled = True
        self.fdm_dynamics_loss_weight = wm_weight
        self.fdm_ccr_loss_weight = ccr_weight
        self.fdm_ccr_margin = 0.0
        self.fdm_ccr_temperature = 0.1
        self.fdm_horizon_weights = [1.0]
        self.fdm_predictor = TinyFDM()


def make_inputs(seed=7):
    torch.manual_seed(seed)
    current_tokens = torch.randn(3, 5, 4)
    target_tokens = torch.randn(3, 5, 4)
    actions_target = torch.randn(3, 2, 2)
    feedforward_actions = torch.randn(3, 2, 2, requires_grad=True)
    stage0_actions = torch.randn(3, 2, 2, requires_grad=True)
    stage1_actions = torch.randn(3, 2, 2, requires_grad=True)
    patch_indices = torch.arange(5).unsqueeze(0).expand(3, -1)
    action_output = {
        "loss": torch.zeros(()),
        "pred_action_stage0": stage0_actions,
        "pred_action_stage1": stage1_actions,
    }
    return action_output, feedforward_actions, actions_target, current_tokens, target_tokens, patch_indices


def gradient_norm(values):
    if isinstance(values, torch.Tensor):
        values = [values]
    gradients = [value.grad for value in values if value.grad is not None]
    return sum(gradient.abs().sum().item() for gradient in gradients)


class TestActEffectCCR(unittest.TestCase):
    def test_world_model_supervision_updates_only_world_model(self):
        model = TinyActEffect(wm_weight=1.0, ccr_weight=0.0)
        inputs = make_inputs()
        loss, metrics = _compute_fdm_loss(model, *inputs)
        loss.backward()

        self.assertGreater(gradient_norm(model.fdm_predictor.parameters()), 0.0)
        self.assertEqual(gradient_norm(inputs[1]), 0.0)
        self.assertEqual(gradient_norm(inputs[0]["pred_action_stage0"]), 0.0)
        self.assertEqual(gradient_norm(inputs[0]["pred_action_stage1"]), 0.0)
        self.assertTrue(torch.allclose(loss, metrics["fdm_gt_loss"]))

    def test_ccr_uses_per_sample_best_reference_and_exact_temperature_scaling(self):
        model = TinyActEffect(wm_weight=0.0, ccr_weight=1.0)
        inputs = make_inputs()
        _, metrics = _compute_fdm_loss(model, *inputs)
        output, ff, _, current, target, patches = inputs
        with torch.no_grad():
            d0 = (model.fdm_predictor(current, output["pred_action_stage0"], patch_indices=patches) - target).square().mean((1, 2))
            dff = (model.fdm_predictor(current, ff, patch_indices=patches) - target).square().mean((1, 2))
            d1 = (model.fdm_predictor(current, output["pred_action_stage1"], patch_indices=patches) - target).square().mean((1, 2))
            dref = torch.minimum(d0, dff)
            logit = (d1 - dref) / model.fdm_ccr_temperature
            expected = model.fdm_ccr_temperature * F.softplus(logit).mean()
        self.assertTrue(torch.allclose(metrics["fdm_dist_ref"], dref.mean()))
        self.assertTrue(torch.allclose(metrics["fdm_ccr_loss"], expected))
        self.assertTrue(torch.allclose(metrics["fdm_ccr_weight"], torch.sigmoid(logit).mean()))
        self.assertTrue(torch.allclose(metrics["fdm_order_stage1_ref"], (d1 < dref).float().mean()))

    def test_ccr_updates_refined_policy_and_world_model_but_not_references(self):
        model = TinyActEffect(wm_weight=0.0, ccr_weight=1.0)
        inputs = make_inputs()
        loss, _ = _compute_fdm_loss(model, *inputs)
        loss.backward()

        self.assertGreater(gradient_norm(model.fdm_predictor.parameters()), 0.0)
        self.assertGreater(gradient_norm(inputs[0]["pred_action_stage1"]), 0.0)
        self.assertEqual(gradient_norm(inputs[0]["pred_action_stage0"]), 0.0)
        self.assertEqual(gradient_norm(inputs[1]), 0.0)

    def test_feedforward_action_supervision_has_a_policy_gradient(self):
        inputs = make_inputs()
        feedforward_loss = F.l1_loss(inputs[1], inputs[2])
        feedforward_loss.backward()
        self.assertGreater(gradient_norm(inputs[1]), 0.0)

    def test_training_forward_combines_all_three_objectives(self):
        class TinyQwen(nn.Module):
            def __init__(self):
                super().__init__()
                self.embeddings = nn.Embedding(128, 4)

            def build_qwenvl_inputs(self, images, instructions):
                del images
                count = len(instructions)
                return {
                    "input_ids": torch.tensor([[2, 99, 99, 3]] * count),
                    "attention_mask": torch.ones(count, 4, dtype=torch.long),
                }

            def forward(self, input_ids, **kwargs):
                del kwargs
                return SimpleNamespace(hidden_states=[self.embeddings(input_ids)])

        class TinyMIP(nn.Module):
            def __init__(self):
                super().__init__()
                self.stage0 = nn.Parameter(torch.zeros(2, 2))
                self.stage1 = nn.Parameter(torch.ones(2, 2))
                self.state_encoder = None

            def forward(self, condition, actions, states, encoder_attention_mask=None):
                del condition, states, encoder_attention_mask
                stage0 = self.stage0.unsqueeze(0).expand_as(actions)
                stage1 = self.stage1.unsqueeze(0).expand_as(actions)
                loss0 = (stage0 - actions).square().mean()
                loss1 = (stage1 - actions).square().mean()
                return {
                    "loss": loss0 + loss1,
                    "action_loss": loss0 + loss1,
                    "mip_action_loss0": loss0,
                    "mip_action_loss1": loss1,
                    "pred_action_stage0": stage0,
                    "pred_action_stage1": stage1,
                }

        model = ActEffect.__new__(ActEffect)
        nn.Module.__init__(model)
        model.qwen_vl_interface = TinyQwen()
        model.action_model = TinyMIP()
        model.feedforward_head = nn.Sequential(nn.Linear(4, 4), nn.GELU(), nn.Linear(4, 2))
        model.feedforward_loss_weight = 0.1
        model.fdm_predictor = TinyFDM()
        model.fdm_enabled = True
        model.fdm_dynamics_loss_weight = 1.0
        model.fdm_ccr_loss_weight = 1.0
        model.fdm_ccr_margin = 0.0
        model.fdm_ccr_temperature = 0.1
        model.fdm_horizon_weights = [1.0]
        model.fdm_multi_horizon = False
        model.fdm_condition_num_images = 1
        model.action_horizon = 2
        model.action_token = "<robot_action_0>"
        model.action_token_id = 99

        current = torch.randn(1, 5, 4)
        future = torch.randn(1, 5, 4)
        dino_condition = torch.randn(1, 5, 4)
        patches = torch.arange(5).unsqueeze(0)
        samples = [{
            "image": [object()],
            "future_image": [object()],
            "lang": "Move the object",
            "action": torch.zeros(2, 2).numpy(),
        }]
        with patch(
            "starVLA.model.framework.VLM4A.ActEffect._encode_dino",
            side_effect=[(current, dino_condition, patches), (future, None, patches)],
        ):
            output = model.forward(samples)

        expected = (
            output["raw_action_loss"]
            + model.feedforward_loss_weight * output["feedforward_action_loss"]
            + output["fdm_loss"]
        )
        self.assertTrue(torch.allclose(output["action_loss"].detach(), expected))
        output["action_loss"].backward()
        self.assertGreater(gradient_norm(model.feedforward_head.parameters()), 0.0)
        self.assertGreater(gradient_norm(model.qwen_vl_interface.parameters()), 0.0)
        self.assertGreater(gradient_norm(model.fdm_predictor.parameters()), 0.0)


if __name__ == "__main__":
    unittest.main()
