from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from vla_adapt.action_validation import instrument


def tensor_value(value):
    tensor = Mock()
    tensor.clone.return_value = tensor
    tensor.cpu.return_value = tensor
    tensor.tolist.return_value = [[value]]
    return tensor


def controller(value):
    return SimpleNamespace(qpos=tensor_value(value), _target_qpos=tensor_value(value + 1))


class ActionProbeTests(unittest.TestCase):
    def test_trace_follows_controller_replacement_on_reset(self):
        agent = SimpleNamespace(controller=SimpleNamespace(
            controllers={'arm': controller(1), 'gripper': controller(10)}))
        env = SimpleNamespace(env=SimpleNamespace(unwrapped=SimpleNamespace(agent=agent)))
        env.step = Mock(return_value=({'states': tensor_value(0)}, 0., False, False, {}))
        trace = []
        instrument(env, trace)
        env.step(tensor_value(0), auto_reset=False)

        # Single-environment ManiSkill resets replace the controller objects.
        agent.controller = SimpleNamespace(controllers={'arm': controller(3), 'gripper': controller(30)})
        env.step(tensor_value(0), auto_reset=False)
        self.assertEqual([row['arm_before'] for row in trace], [[[1]], [[3]]])
        self.assertEqual([row['arm_target'] for row in trace], [[[2]], [[4]]])
        self.assertEqual(trace[-1]['gripper_target'], [[31]])

    def test_budget_stops_before_an_extra_native_step(self):
        native_step = Mock()
        env = SimpleNamespace(step=native_step)
        instrument(env, [{}] * 100)
        with self.assertRaisesRegex(AssertionError, 'budget'):
            env.step(tensor_value(0))
        native_step.assert_not_called()


if __name__ == '__main__':
    unittest.main()
