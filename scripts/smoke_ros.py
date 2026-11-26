#!/usr/bin/env python3
"""Real ROS middleware + real model smoke test. Run inside course Docker.

Publishes an actual JPEG with a known header; checks mono8 result size, IDs,
stamp, frame_id and byte count. No mocked rclpy or fake inference.
"""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'semantic_mapping'))
import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from semantic_mapping.segmentation_node import SegmentationNode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    rclpy.init(args=['--ros-args', '-p', f'model:={args.model}', '-p', 'local_files_only:=true',
                    '-p', 'use_sim_time:=false'])
    worker = SegmentationNode()
    probe = Node('segmentation_contract_probe')
    received = []
    publisher = probe.create_publisher(CompressedImage, '/alphasense_driver_ros/cam0/debayered/image/compressed', 1)
    subscription = probe.create_subscription(Image, '/semantic/labels', received.append, 5)
    executor = SingleThreadedExecutor()
    executor.add_node(worker)
    executor.add_node(probe)
    try:
        image = cv2.imread(str(args.image))
        assert image is not None
        ok, data = cv2.imencode('.jpg', image)
        assert ok
        msg = CompressedImage()
        msg.header.frame_id = 'cam0_optical_frame'
        msg.header.stamp.sec, msg.header.stamp.nanosec = 1710255669, 397747308
        msg.format, msg.data = 'jpeg', data.tobytes()
        deadline = time.monotonic() + 30
        while publisher.get_subscription_count() < 1 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.1)
        assert publisher.get_subscription_count() >= 1, 'ROS discovery failed'
        publisher.publish(msg)
        while not received and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.1)
        assert received, 'No semantic labels received'
        output = received[0]
        assert output.header == msg.header
        assert output.encoding == 'mono8' and output.is_bigendian == 0
        assert (output.height, output.width) == image.shape[:2]
        assert output.step == output.width
        assert len(output.data) == output.width * output.height
        labels = np.frombuffer(output.data, np.uint8)
        assert set(np.unique(labels)) <= set(range(6))
        assert np.any(labels != 0), 'All predictions unexpectedly unknown'
        print('PASS: actual ROS CompressedImage -> CUDA SegFormer -> Image mono8; original header, dimensions, IDs and bytes verified')
    finally:
        executor.shutdown()
        probe.destroy_subscription(subscription)
        probe.destroy_node()
        worker.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
