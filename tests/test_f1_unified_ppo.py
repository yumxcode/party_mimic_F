"""PPO math and collection boundary tests; no production checkpoint or Warp required."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_unified_ppo as ppo

try:
    import torch
except ImportError:
    torch = None


class CliTest(unittest.TestCase):
    def test_defaults(self):
        args = ppo.parse_args(["--input-ckpt", "in.pt", "--motion-dir", "motions", "--out", "out.pt"])
        self.assertEqual(args.num_envs, 4096)
        self.assertFalse(args.reference_contact_phase)

    def test_contact_phase_is_opt_in(self):
        args = ppo.parse_args(["--input-ckpt", "in.pt", "--motion-dir", "motions", "--out", "out.pt",
                               "--iterations", "0", "--reference-contact-phase"])
        self.assertTrue(args.reference_contact_phase)
        self.assertFalse(args.geometry_objective)


@unittest.skipIf(torch is None, "requires torch")
class PpoTest(unittest.TestCase):
    def test_gae_timeouts_terminations_and_rollout_end(self):
        r = torch.ones(3, 3)
        v = torch.tensor([[1., 2., 3.], [10., 20., 30.], [100., 200., 300.]])
        final = torch.tensor([1000., 2000., 3000.])
        timeout = torch.tensor([[float("nan"), 4., float("nan")], [0., 0., 0.], [0., 0., 8.]])
        done = torch.tensor([[True, True, False], [False, False, False], [False, False, True]])
        term = torch.tensor([[True, False, False], [False, False, False], [False, False, False]])
        adv, y = ppo.gae(r, v, final, timeout, done, term, gamma=.5, lam=1.)
        torch.testing.assert_close(y, torch.tensor([[1., 3., 2.75], [251.5, 501.5, 3.5], [501., 1001., 5.]]))
        torch.testing.assert_close(adv + v, y)

    def test_reset_history_and_chronology(self):
        prior = torch.tensor([[[1.], [2.], [3.]], [[1.], [2.], [3.]]])
        torch.testing.assert_close(ppo.history_step(prior, torch.tensor([[4.], [5.]]), torch.tensor([False, True])),
                                   torch.tensor([[[2.], [3.], [4.]], [[5.], [5.], [5.]]]))

    def test_gaussian_density_and_kl(self):
        mu = torch.tensor([[0., 0.], [1., -1.]])
        sd = torch.tensor([.15, .12])
        raw = mu + torch.tensor([.2, -.1])
        old = torch.distributions.Normal(mu, sd)
        new = torch.distributions.Normal(mu + .05, sd * 1.1)
        torch.testing.assert_close(ppo.gaussian_logp(raw, mu, sd.log()), old.log_prob(raw).sum(-1))
        torch.testing.assert_close(ppo.gaussian_kl(mu, sd.log(), new.loc, new.scale.log()),
                                   torch.distributions.kl_divergence(old, new).sum(-1))

    def test_collection_uses_pre_reset_state_frame_and_context(self):
        class Env:
            num_envs, device = 2, "cpu"
            motion = SimpleNamespace(goal=lambda f, k: f.float().unsqueeze(-1))
            mdp = SimpleNamespace(critic_features=lambda s, f, xi: s + xi)
            layout = SimpleNamespace(normalize=lambda xi: xi)
            ep_step = torch.zeros(2, dtype=torch.long)
            f = torch.tensor([4, 10])
            xi = torch.tensor([[2.], [3.]])

            def state(self):
                return self.f.float().unsqueeze(-1)

            def observe(self):
                return self.state()

            def step_core(self, act):
                self.f += 1
                self.ep_step += 1
                return dict(r=torch.ones(2), done=torch.tensor([True, True]), term=torch.tensor([False, True]),
                            f=self.f - 1, s1=torch.tensor([[50.], [60.]]), xi=self.xi.clone())

            def step_tail(self, out):
                self.f.fill_(100)
                self.xi.fill_(200)
                self.ep_step.zero_()

        def critic(x):
            return x.sum(-1)

        critic.norm = SimpleNamespace(mean=torch.zeros(2))
        collector = ppo.Collector(Env(), lambda hist, goal: hist[:, -1] * .01, critic, torch.tensor([math.log(.15)]),
                                  SimpleNamespace(rollout_steps=1, compile_mdp=False, gamma=.5, lam=1.),
                                  SimpleNamespace(H=2, O=1, K=1, G=1, J=1), lambda x: x)
        _, _, target, _, _ = collector.collect()
        torch.testing.assert_close(target, torch.tensor([1. + .5 * (50. + 2. + 5.), 1.]))
        torch.testing.assert_close(collector.buf["hist"][0, :, :, 0], torch.tensor([[4., 4.], [10., 10.]]))

    def test_update_preserves_frozen_policy_during_critic_warmup(self):
        torch.manual_seed(10)

        class Actor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 1)

            def forward(self, hist, g):
                return self.linear(torch.cat((hist.flatten(1), g), -1))

        actor, critic = Actor(), torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Flatten(0))
        log_std = torch.nn.Parameter(torch.tensor([math.log(.15)]))
        opts = (torch.optim.Adam([*actor.parameters(), log_std], lr=1e-4), torch.optim.Adam(critic.parameters(), lr=1e-3))
        args = SimpleNamespace(epochs=2, minibatch_size=5, target_kl=.02, clip=.2)
        hist, g, feat = torch.randn(8, 1, 1), torch.randn(8, 1), torch.randn(8, 1)
        with torch.no_grad():
            mean = actor(hist, g)
            eps = torch.randn_like(mean)
            raw = mean + log_std.exp() * eps
            old_std = log_std.clone()
            batch = dict(hist=hist, goal=g, features=feat, mean=mean, raw=raw, logp=ppo.gaussian_logp(raw, mean, old_std))
            actor0 = actor.linear.weight.clone()
            value0 = critic[0].weight.clone()
        for active in (False, True):
            stats = ppo.optimize(actor, critic, log_std, opts, batch, eps.flatten(), feat.flatten(), old_std, args, active)
            self.assertTrue(torch.isfinite(stats).all())
            self.assertEqual(torch.equal(actor0, actor.linear.weight), not active)
            self.assertFalse(torch.equal(value0, critic[0].weight))


if __name__ == "__main__":
    unittest.main()
