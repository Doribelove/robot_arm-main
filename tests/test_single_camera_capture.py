import importlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch


class SingleCameraCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ("rclpy", "rclpy.node", "rclpy.qos", "sensor_msgs", "sensor_msgs.msg",
                 "cv_bridge", "dm_env", "h5py")
        dependencies = {name: MagicMock() for name in names}
        dependencies["rclpy.node"].Node = object
        dependencies["dm_env"].TimeStep = SimpleNamespace
        with patch.dict(sys.modules, dependencies):
            cls.module = importlib.import_module("collect_data_ros2_pkl")

    def test_capture_resumes_after_an_incomplete_frame(self):
        collector = Mock()
        collector.args = SimpleNamespace(frame_rate=5, max_timesteps=2,
                                         use_depth_image=False, camera_names=["cam_main"])
        collector.puppet_arm_deque = [object()]
        collector.color_image_deque = [object()]
        joint = SimpleNamespace(position=[1.0], velocity=[0.0], effort=[0.0])
        collector.get_frame.side_effect = [(joint, "first", None), False, (joint, "second", None)]
        collector.bridge.imgmsg_to_cv2.side_effect = lambda image, desired_encoding: image
        # Without a separate executor thread a ROS timer cannot wake its own caller.
        collector.create_rate.return_value.sleep.side_effect = AssertionError("timer blocked capture")
        with patch.object(self.module.select, "select", return_value=([], [], [])), \
                patch.object(self.module.time, "sleep") as delay:
            steps, actions = self.module.ArmDataCollector.collect_data(collector)
        self.assertEqual([s.observation["images"]["cam_main"] for s in steps], ["first", "second"])
        self.assertEqual(len(actions), len(steps))
        self.assertEqual(delay.call_args_list, [call(0.2)] * 3)

    def test_nonpositive_rate_is_rejected_before_capture(self):
        for rate in (0, -1):
            with self.subTest(rate=rate):
                collector = Mock()
                collector.args = SimpleNamespace(frame_rate=rate)
                with self.assertRaisesRegex(ValueError, "frame_rate must be positive"):
                    self.module.ArmDataCollector.collect_data(collector)
                collector.get_frame.assert_not_called()
