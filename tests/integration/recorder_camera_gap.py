"""Replay RGB and depth camera gaps through the ROS 2 collector on loopback."""

import argparse
import os
import struct
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

GAP_SECONDS = 1.3
MODES = ("rgb", "delayed-depth")


def replay(mode):
    import h5py
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from collect_data_ros2_pkl import ArmDataCollector, save_data

    use_depth = mode == "delayed-depth"
    first_frame = threading.Event()
    gap_observed = threading.Event()

    class ObservedCollector(ArmDataCollector):
        def get_frame(self):
            frame = super().get_frame()
            if frame:
                first_frame.set()
            elif first_frame.is_set() and not gap_observed.is_set():
                # In the RGBD case the second RGB message must be queued already.
                if not use_depth or (self.color_image_deque and not self.depth_image_deque):
                    gap_observed.set()
                    print(f"{mode}: collector is waiting for the missing image", flush=True)
            return frame

    prefix = "/replay_" + uuid4().hex
    args = SimpleNamespace(puppet_arm_topic=prefix + "/joints", color_topic=prefix + "/rgb",
                           depth_topic=prefix + "/depth", use_depth_image=use_depth,
                           frame_rate=5, max_timesteps=2, camera_names=["cam_main"])
    rclpy.init()
    source = Node("recorder_fixture")
    collector = ObservedCollector(args)
    joints = source.create_publisher(JointState, args.puppet_arm_topic, 1000)
    color = source.create_publisher(Image, args.color_topic, qos_profile_sensor_data)
    depth = (source.create_publisher(Image, args.depth_topic, qos_profile_sensor_data)
             if use_depth else None)
    publishers = [joints, color] if depth is None else [joints, color, depth]
    stop = threading.Event()

    def publish_rgb(value, stamp):
        msg = Image(width=1, height=1, step=3, encoding="rgb8", data=[value] * 3)
        msg.header.stamp = stamp
        color.publish(msg)

    def publish_depth(value, stamp):
        msg = Image(width=1, height=1, step=2, encoding="16UC1", data=struct.pack("<H", value))
        msg.header.stamp = stamp
        depth.publish(msg)

    def publish():
        joint = JointState(position=[1.] * 7, velocity=[0.] * 6, effort=[0.] * 7)
        first_stamp = source.get_clock().now().to_msg()
        publish_rgb(1, first_stamp)
        if use_depth:
            publish_depth(1001, first_stamp)
        gap_started = time.monotonic()
        second_stamp = None
        measured_gap = None
        while not stop.is_set():
            stamp = source.get_clock().now().to_msg()
            joint.header.stamp = stamp
            joints.publish(joint)
            if use_depth and first_frame.is_set() and second_stamp is None:
                second_stamp = stamp
                publish_rgb(2, stamp)
                gap_started = time.monotonic()
            if measured_gap is None and gap_observed.is_set() and time.monotonic() - gap_started >= GAP_SECONDS:
                if use_depth:
                    # Same acquisition timestamp as RGB #2, later delivery on the depth topic.
                    publish_depth(2002, second_stamp)
                else:
                    publish_rgb(2, stamp)
                measured_gap = time.monotonic() - gap_started
                print(f"{mode}: released missing image after {measured_gap:.3f} s", flush=True)
            stop.wait(0.02)
        return measured_gap

    try:
        discovery_deadline = time.monotonic() + 8
        while not all(pub.get_subscription_count() for pub in publishers):
            if time.monotonic() >= discovery_deadline:
                raise TimeoutError(f"ROS 2 discovery did not match the {mode} subscriptions")
            time.sleep(0.02)
        with ThreadPoolExecutor(max_workers=1) as executor:
            publishing = executor.submit(publish)
            try:
                steps, actions = collector.collect_data()
            finally:
                stop.set()
            gap = publishing.result()
        pixels = [int(step.observation["images"]["cam_main"][0, 0, 0]) for step in steps]
        if pixels != [1, 2] or len(actions) != 2:
            raise AssertionError(f"Captured frames {pixels} and {len(actions)} action entries")
        if gap is None or gap < GAP_SECONDS:
            raise AssertionError(f"Collector did not exercise the expected {GAP_SECONDS} s gap")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode"
            save_data(args, steps, actions, str(path))
            with h5py.File(path.with_suffix(".hdf5"), "r") as episode:
                rgb = episode["observations/images/cam_main"]
                assert rgb.shape == (2, 1, 1, 3) and rgb.dtype.name == "uint8"
                assert rgb[:, 0, 0, :].tolist() == [[1, 1, 1], [2, 2, 2]]
                assert ("observations/images_depth" in episode) == use_depth
                if use_depth:
                    depths = episode["observations/images_depth/cam_main"]
                    assert depths.shape == (2, 1, 1) and depths.dtype.name == "uint16"
                    assert depths[:, 0, 0].tolist() == [1001, 2002]
        print(f"{mode}: HDF5 RGB [1, 2], " + ("depth uint16 [1001, 2002]" if use_depth else "depth disabled")
              + f", 2 action entries, gap {gap:.3f} s", flush=True)
    finally:
        source.destroy_node()
        collector.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=MODES, help="run one case (default: run both)")
    args = parser.parse_args()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    os.environ.setdefault("ROS_DOMAIN_ID", "79")
    # A stalled ROS rate can block its own executor, so enforce the deadline from outside.
    for case in ([args.case] if args.case else MODES):
        process = get_context("spawn").Process(target=replay, args=(case,))
        process.start()
        process.join(20)
        if process.is_alive():
            process.kill()
            process.join()
            sys.exit(f"{case}: capture timed out after 20 s")
        if process.exitcode:
            sys.exit(process.exitcode)
