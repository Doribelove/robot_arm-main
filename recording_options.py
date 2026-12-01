"""Shared command-line options for the ROS 2 data recorders."""
import argparse


def _parse_bool(value):
    normalized = value.casefold()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean such as true or false, got {value!r}")


def add_depth_image_option(parser):
    parser.add_argument(
        "--use_depth_image", type=_parse_bool, default=True, metavar="BOOL",
        help="是否采集并保存深度图像（true 或 false，默认 true）",
    )
