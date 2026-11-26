#!/usr/bin/env python3
"""Extract reproducible camera samples from ROS 2 sqlite3/MCAP bags (in Docker)."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bag', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--camera', default='cam0', choices=['cam0', 'cam1', 'cam2'])
    p.add_argument('--interval', type=float, default=10)
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--count', type=int, default=24)
    args = p.parse_args()
    if args.interval <= 0 or args.start < 0 or args.count < 1:
        p.error('interval/count must be positive, start nonnegative')
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Choose an empty output folder')
    topic = f'/alphasense_driver_ros/{args.camera}/debayered/image/compressed'
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.bag), storage_id=''), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if types.get(topic) != 'sensor_msgs/msg/CompressedImage':
        p.error(f'Missing CompressedImage topic: {topic}; available: {list(types)}')
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    args.output.mkdir(parents=True, exist_ok=True)
    first_ns, next_offset, rows = None, args.start, []
    while reader.has_next() and len(rows) < args.count:
        _, data, bag_ns = reader.read_next()
        if first_ns is None:
            first_ns = bag_ns
        offset = (bag_ns-first_ns)/1e9
        if offset < next_offset:
            continue
        msg = deserialize_message(data, CompressedImage)
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot decode image at {bag_ns}')
        name = f'{args.camera}_{len(rows):04d}_{offset:09.3f}.png'
        if not cv2.imwrite(str(args.output / name), image):
            raise OSError(name)
        rows.append(dict(file=name, bag=str(args.bag), topic=topic, bag_time_ns=bag_ns,
                         stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
                         frame_id=msg.header.frame_id, offset_s=offset, height=image.shape[0], width=image.shape[1]))
        next_offset = offset + args.interval
    if not rows:
        raise RuntimeError('No frames at requested offset')
    with open(args.output / 'manifest.csv', 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Extracted {len(rows)} images; manifest includes original timestamps and frames')


if __name__ == '__main__':
    main()
