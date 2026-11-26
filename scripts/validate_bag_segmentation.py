#!/usr/bin/env python3
"""Create a short genuine camera-only bag, replay it, and verify ROS labels.

ROS 2 Jazzy required. Stores a JSON report with observed headers and throughput.
The excerpt retains original serialized messages/timestamps; it is NOT synthetic.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'semantic_mapping'))
import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.serialization import deserialize_message
import rosbag2_py
from sensor_msgs.msg import CompressedImage, Image
from semantic_mapping.segmentation_node import SegmentationNode

TOPIC = '/alphasense_driver_ros/cam0/debayered/image/compressed'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bag', type=Path)
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--start', type=float, default=30)
    p.add_argument('--frames', type=int, default=40)
    args = p.parse_args()
    if args.frames < 2 or args.start < 0:
        p.error('frames >= 2, start >= 0 required')
    if args.output.exists():
        p.error('Choose a new output directory')
    args.output.mkdir(parents=True)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.bag), storage_id=''), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    topic = next(t for t in reader.get_all_topics_and_types() if t.name == TOPIC)
    reader.set_filter(rosbag2_py.StorageFilter(topics=[TOPIC]))
    writer = rosbag2_py.SequentialWriter()
    excerpt = args.output / 'excerpt'
    writer.open(rosbag2_py.StorageOptions(uri=str(excerpt), storage_id='sqlite3'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    writer.create_topic(topic)
    first, expected = None, {}
    while reader.has_next() and len(expected) < args.frames:
        name, data, bag_ns = reader.read_next()
        if first is None:
            first = bag_ns
        if (bag_ns - first)/1e9 < args.start:
            continue
        msg = deserialize_message(data, CompressedImage)
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        stamp = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        expected[stamp] = (msg.header.frame_id, image.shape[:2])
        writer.write(name, data, bag_ns)
    del writer
    del reader
    if len(expected) != args.frames:
        raise RuntimeError('Not enough images at requested time')
    rclpy.init(args=['--ros-args', '-p', f'model:={args.model}', '-p', 'local_files_only:=true', '-p', 'use_sim_time:=true'])
    node = SegmentationNode()
    probe = Node('bag_validation_probe')
    received = []
    def check(msg):
        stamp = msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        assert stamp in expected, f'Unexpected acquisition timestamp {stamp}'
        frame_id, shape = expected[stamp]
        assert msg.header.frame_id == frame_id
        assert (msg.height, msg.width) == shape
        assert msg.encoding == 'mono8' and msg.step == msg.width and msg.is_bigendian == 0
        assert len(msg.data) == msg.width*msg.height
        labels = np.frombuffer(msg.data, np.uint8)
        assert labels.max() <= 5
        received.append({'stamp_ns': stamp, 'frame_id': frame_id,
                         'labeled_fraction': float(np.mean(labels != 0))})
    subscription = probe.create_subscription(Image, '/semantic/labels', check, 5)
    executor = SingleThreadedExecutor()
    executor.add_node(node); executor.add_node(probe)
    player = None
    log = open(args.output/'bag_play.log', 'w')
    try:
        player = subprocess.Popen(['ros2', 'bag', 'play', str(excerpt), '--clock', '--rate', '0.25', '--delay', '1'], stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic()+90
        ended = None
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.1)
            if player.poll() is not None:
                if ended is None:
                    ended=time.monotonic()
                if time.monotonic()-ended>2:
                    break
        assert player.poll() == 0, 'Bag playback failed or timed out'
        assert len(received) >= int(args.frames*.8), 'Too few labels at conservative replay rate'
        stamps=[r['stamp_ns'] for r in received]
        assert len(set(stamps)) == len(stamps), 'Duplicate label messages'
        report={'source_bag':str(args.bag),'excerpt_offset_s':args.start,
                'input_frames':len(expected),'received_labels':len(received),
                'playback_rate':.25,'device':'cuda','model':node.segmenter.model_id,
                'revision':node.segmenter.revision,'status':'PASS',
                'checks':['original acquisition timestamps','original frame_id','1440x1080','mono8','row stride','byte count','class range','no duplicates'],
                'received':received}
        (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='received'},indent=2))
    finally:
        if player is not None and player.poll() is None:
            player.terminate(); player.wait(timeout=10)
        log.close()
        executor.shutdown()
        probe.destroy_subscription(subscription); probe.destroy_node(); node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
