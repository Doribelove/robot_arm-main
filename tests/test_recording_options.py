import importlib
import io
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import MagicMock, patch


RECORDERS = ("collect_data_ros2_1126_up", "collect_data_ros2_1126_down", "collect_data_ros2_pkl")


class DepthOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Argument parsing runs before a recorder creates its node or opens a camera.
        names = ("rclpy", "rclpy.node", "rclpy.qos", "sensor_msgs", "sensor_msgs.msg",
                 "cv_bridge", "dm_env", "h5py")
        dependencies = {name: MagicMock() for name in names}
        dependencies["rclpy.node"].Node = object
        with patch.dict(sys.modules, dependencies):
            cls.recorders = [importlib.import_module(name) for name in RECORDERS]

    def test_default_and_explicit_depth_values(self):
        for recorder in self.recorders:
            for value, expected in ((None, True), ("True", True), ("1", True), ("on", True),
                                    ("YES", True), ("False", False), ("0", False), ("OFF", False),
                                    ("no", False)):
                with self.subTest(recorder=recorder.__name__, value=value):
                    option = [] if value is None else ["--use_depth_image", value]
                    with patch.object(sys, "argv", [recorder.__name__, *option]):
                        self.assertIs(recorder.get_arguments().use_depth_image, expected)

    def test_invalid_value_is_reported_by_the_parser(self):
        for recorder in self.recorders:
            with self.subTest(recorder=recorder.__name__):
                error = io.StringIO()
                with patch.object(sys, "argv", [recorder.__name__, "--use_depth_image", "maybe"]):
                    with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                        recorder.get_arguments()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("--use_depth_image", error.getvalue())
                self.assertIn("maybe", error.getvalue())
