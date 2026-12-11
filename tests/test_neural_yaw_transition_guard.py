"""Causal cooldown and normal-motion preservation checks."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_transition_guard_v01.py'
SPEC=importlib.util.spec_from_file_location('transition_guard',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)

LIMITS=dict(min_energy=.1,activity_jump=1.,pattern_change=.1)
CLEAN=dict(spatial_energy=1.,activity_jump=.1,pattern_change=.01)


class TransitionGuardTests(unittest.TestCase):
    def test_no_forced_rejection_for_clean_response(self):
        guard=MODULE.TransitionGuard(LIMITS,8)
        for _ in range(30):self.assertTrue(guard.update(CLEAN,True)[0])

    def test_cooldown_requires_eight_history_steps_and_two_clean_confirmations(self):
        guard=MODULE.TransitionGuard(LIMITS,8)
        bad=dict(CLEAN,activity_jump=2.)
        self.assertFalse(guard.update(bad,True)[0])
        for _ in range(8):self.assertFalse(guard.update(CLEAN,True)[0])
        self.assertFalse(guard.update(CLEAN,True)[0])
        self.assertTrue(guard.update(CLEAN,True)[0])

    def test_future_changes_cannot_modify_prior_decisions(self):
        prefix=[CLEAN]*4+[dict(CLEAN,pattern_change=.5)]+[CLEAN]*2
        a=MODULE.TransitionGuard(LIMITS,8);b=MODULE.TransitionGuard(LIMITS,8)
        aa=[a.update(f,True) for f in prefix+[CLEAN]*15]
        bb=[b.update(f,True) for f in prefix+[dict(CLEAN,spatial_energy=0.)]*15]
        self.assertEqual(aa[:len(prefix)],bb[:len(prefix)])
        self.assertFalse(b.update(CLEAN,False)[0])


if __name__=='__main__':unittest.main()
