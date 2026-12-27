import unittest
from collections import deque
from types import SimpleNamespace

from recording_frames import take_synchronized_frame


def message(nanoseconds):
    stamp = SimpleNamespace(sec=1_700_000_000, nanosec=nanoseconds)
    return SimpleNamespace(header=SimpleNamespace(stamp=stamp))


class RecordingFrameTests(unittest.TestCase):
    def test_paused_camera_does_not_repeat_frames(self):
        joints, color, miivii = (deque([message(10)]) for _ in range(3))
        self.assertIsNotNone(take_synchronized_frame(joints, color, miivii))
        self.assertIsNone(take_synchronized_frame(joints, color, miivii))

        fresh_joints, fresh_color, fresh_miivii = (message(20) for _ in range(3))
        joints.append(fresh_joints)
        color.append(fresh_color)
        self.assertIsNone(take_synchronized_frame(joints, color, miivii))
        miivii.append(fresh_miivii)
        self.assertEqual(
            take_synchronized_frame(joints, color, miivii),
            (fresh_joints, fresh_color, fresh_miivii, None),
        )
        self.assertIsNone(take_synchronized_frame(joints, color, miivii))

    def test_alignment_discards_older_samples_but_keeps_future_ones(self):
        joints = deque(message(t) for t in (10, 30, 70))
        color = deque(message(t) for t in (10, 20, 40))
        miivii = deque(message(t) for t in (10, 30))
        self.assertEqual(
            take_synchronized_frame(joints, color, miivii),
            (message(30), message(40), message(30), None),
        )
        self.assertEqual(list(joints), [message(70)])

    def test_delayed_camera_sample_does_not_lower_the_alignment_time(self):
        joints = deque(message(t) for t in (19, 50, 60))
        color = deque(message(t) for t in (50, 70))
        miivii = deque(message(t) for t in (50, 19))

        self.assertEqual(
            take_synchronized_frame(joints, color, miivii),
            (message(50), message(50), message(50), None),
        )
        self.assertEqual(list(joints), [message(60)])
        self.assertEqual(list(color), [message(70)])
        self.assertFalse(miivii)

    def test_shuffled_joint_samples_keep_the_newer_frame_for_the_next_capture(self):
        future_joint, older_joint, aligned_joint = (message(t) for t in (90, 30, 50))
        joints = deque([future_joint, older_joint, aligned_joint])
        color, miivii = (deque([message(50)]) for _ in range(2))

        self.assertIs(take_synchronized_frame(joints, color, miivii)[0], aligned_joint)
        self.assertEqual(list(joints), [future_joint])
        color.append(message(90))
        miivii.append(message(90))
        self.assertIs(take_synchronized_frame(joints, color, miivii)[0], future_joint)

    def test_depth_is_required_and_consumed_when_enabled(self):
        joints, color, miivii = (deque([message(10)]) for _ in range(3))
        depth = deque()
        self.assertIsNone(take_synchronized_frame(joints, color, miivii, depth))
        depth.append(message(10))
        self.assertEqual(
            take_synchronized_frame(joints, color, miivii, depth),
            (message(10), message(10), message(10), message(10)),
        )
        self.assertFalse(any((joints, color, miivii, depth)))
