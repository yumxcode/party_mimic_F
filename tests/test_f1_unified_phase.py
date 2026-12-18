"""H10 contact-phase tests: no simulator steps, training, or real checkpoint required."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
HAS_TORCH = all(importlib.util.find_spec(mod) for mod in ("numpy", "torch"))
HAS_ONNX = all(importlib.util.find_spec(mod) for mod in ("onnx", "onnxruntime"))
HAS_D2 = all(importlib.util.find_spec(mod) for mod in ("mujoco", "mjlab"))
if HAS_TORCH:
    import torch
    import f1_unified_export as E
    import f1_unified_ppo as PPO
    import f1_unified_stack as S
    from f1_unified_phase import PhaseActor, ReferenceContactPhase, VERSION


def flat_goal(batch=1):
    g = torch.zeros(batch, S.K, S.G // S.K)
    g[..., 3] = g[..., 6] = 1  # row-major first two columns of identity
    return g


@unittest.skipUnless(HAS_TORCH, "requires torch and numpy")
class FeaturesTest(unittest.TestCase):
    def test_sole_height_and_root_roll_layout(self):
        phase = ReferenceContactPhase()
        g = flat_goal(2)
        g[1, :, 2] = .1
        g[1, :, 6] = 0.
        g[1, :, 8] = 1.  # reference root roll +pi/2: its local y points up
        z = phase.sole_height(g.flatten(1))
        torch.testing.assert_close(z[0], torch.full((S.K, 2), -.10005 - .13595 - .33 - .0336583 - .002))
        left_y = .06945 + .08505 + .02845 - .02695 - .0395003
        right_y = -.06945 - .08505 - .02845 + .02695 - .0365003
        torch.testing.assert_close(z[1], torch.tensor([left_y + .098, right_y + .098]).expand(S.K, 2))

    def test_support_swing_flight_and_tail(self):
        phase = ReferenceContactPhase()
        g = flat_goal(3)
        g[1, :, 18] = 1.  # left knee bend raises the sole
        g[2, 4:7, 2] = .12  # both feet up relative to the window floor
        p = phase(g.flatten(1))
        self.assertEqual(tuple(p.shape), (3, S.K, 3))
        self.assertTrue((p[0, :, :2] > .8).all())
        self.assertTrue((p[0, :, 2] < .03).all())
        self.assertTrue((p[1, :, 0] < .1).all())
        self.assertTrue((p[1, :, 1] > .8).all())
        self.assertGreater(p[2, 5, 2].item(), .95)
        torch.testing.assert_close(p[0, 0], p[0, -1], rtol=0., atol=0.)
        # Reference velocities, arms and planar position are not inputs to the proxy.
        altered = g.clone()
        altered[..., :2] += 1.
        altered[..., 9:15] += 1.
        altered[..., 27:] += 1.
        torch.testing.assert_close(phase(altered.flatten(1)), p, rtol=0., atol=0.)


@unittest.skipUnless(HAS_TORCH and HAS_D2, "requires the D2 Python environment (torch, numpy, mujoco, mjlab)")
class CheckpointTest(unittest.TestCase):
    args = dict(robot="f1", hist=10, goal_frames=10, pi_ref_skip=True, enc_hidden="16", dec_hidden="16")

    def setUp(self):
        torch.manual_seed(1)
        self.parent = E.new_actor(self.args).eval()
        self.obs = torch.randn(3, S.H, S.O)
        self.goal = flat_goal(3)
        self.goal[1, :, 18] = 1.
        self.goal[2, 4:7, 2] = .12
        self.goal = self.goal.flatten(1)

    def test_exact_initial_actions_and_gradient_routing(self):
        expected = self.parent(self.obs, self.goal).detach()
        actor = PhaseActor(self.parent).eval()
        actual = actor(self.obs, self.goal)
        self.assertTrue(torch.equal(expected, actual))
        actual.sum().backward()
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.parent.parameters()))
        self.assertGreater(actor.residual[-1].weight.grad.abs().sum().item(), 0.)

    def test_ppo_zero_step_checkpoint_round_trip_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, copied, wrapped, reloaded = (Path(tmp) / f"{i}.pt" for i in range(4))
            torch.save(dict(args=self.args, pi=self.parent.state_dict(), iteration=5, sim_steps=100), original)

            def copy(src, out, *flags):
                PPO.main(["--input-ckpt", str(src), "--out", str(out), "--motion-dir", tmp,
                          "--device", "cpu", "--iterations", "0", *flags])

            copy(original, copied)
            self.assertEqual(torch.load(copied, weights_only=False)["args"], self.args)
            copy(copied, wrapped, "--reference-contact-phase")
            obj = torch.load(wrapped, weights_only=False)
            self.assertEqual(obj["args"][E.PHASE_ARG], VERSION)
            self.assertEqual(obj["sim_steps"], 100)
            self.assertEqual(obj["iteration"], 5)
            self.assertEqual({key.removeprefix("parent.") for key in obj["pi"] if key.startswith("parent.")},
                             set(self.parent.state_dict()))
            copy(wrapped, reloaded, "--reference-contact-phase")
            actor, _ = E.load_actor(reloaded, expected_history=S.H)
            self.assertTrue(torch.equal(actor(self.obs, self.goal), self.parent(self.obs, self.goal)))
            for bad_args in ({E.PHASE_ARG: "unknown"}, {E.PHASE_ARG: VERSION, "hist": 20}):
                with self.assertRaisesRegex(ValueError, "unsupported reference contact phase"):
                    E.new_actor(dict(self.args, **bad_args))

    @unittest.skipUnless(HAS_ONNX, "requires onnx and onnxruntime")
    def test_nonzero_phase_torch_onnx_parity(self):
        import onnxruntime as ort

        actor = PhaseActor(self.parent).eval()
        with torch.no_grad():
            # Route a known flight channel through the residual (no optimization).
            actor.residual[0].weight.zero_()
            actor.residual[0].bias.zero_()
            actor.residual[0].weight[0, 5 * 3 + 2] = 1.
            actor.residual[-1].weight[0, 0] = 1.
            correction = actor(self.obs, self.goal) - self.parent(self.obs, self.goal)
        self.assertGreater(correction[2, 0].item() - correction[0, 0].item(), .5)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt, graph = Path(tmp) / "phase.pt", Path(tmp) / "phase.onnx"
            torch.save(dict(args=dict(self.args, **{E.PHASE_ARG: VERSION}), pi=actor.state_dict()), ckpt)
            self.assertEqual(E.export(ckpt, graph), S.H)
            session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
            self.assertEqual([(i.name, i.shape) for i in session.get_inputs()],
                             [("obs_history", [1, S.H, S.O]), ("goal", [1, S.G])])
            self.assertEqual([(o.name, o.shape) for o in session.get_outputs()], [("actions", [1, S.J])])
            self.assertEqual(session.get_modelmeta().custom_metadata_map["abi"], S.ABI)
            for obs, goal in zip(self.obs.split(1), self.goal.split(1)):
                result, = session.run(None, {"obs_history": obs.numpy(), "goal": goal.numpy()})
                torch.testing.assert_close(torch.from_numpy(result), actor(obs, goal), atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
