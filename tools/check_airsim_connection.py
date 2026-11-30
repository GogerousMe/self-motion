"""Read-only AirSim connectivity, scene PNG and planar depth check.

Prints diagnostics only; does not move/pause the camera or save experiment data.
AirSim is an optional dependency imported after command-line parsing.
"""
import argparse
import json
import math
import sys


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be positive and finite')
    return number


def pose(response):
    p, q = response.camera_position, response.camera_orientation
    return {
        'position_ned_m': [p.x_val, p.y_val, p.z_val],
        'orientation_xyzw': [q.x_val, q.y_val, q.z_val, q.w_val],
    }


def check(args, airsim, np, cv2):
    client = airsim.VehicleClient(
        ip=args.ip, port=args.port, timeout_value=args.timeout_s)
    if not client.ping():
        raise RuntimeError('AirSim ping returned false')
    versions = {
        'client': client.getClientVersion(),
        'server': client.getServerVersion(),
        'minimum_client': client.getMinRequiredClientVersion(),
        'minimum_server': client.getMinRequiredServerVersion(),
    }
    if (versions['client'] < versions['minimum_client']
            or versions['server'] < versions['minimum_server']):
        raise RuntimeError('Incompatible client/server API versions: ' + str(versions))
    responses = client.simGetImages([
        airsim.ImageRequest(args.camera, airsim.ImageType.Scene, False, True),
        airsim.ImageRequest(args.camera, airsim.ImageType.DepthPlanar, True, False),
    ], vehicle_name=args.vehicle)
    if len(responses) != 2:
        raise RuntimeError('Expected two image responses')
    scene, depth = responses
    for label, response in [('scene', scene), ('depth', depth)]:
        if response.message:
            raise RuntimeError(label + ': ' + response.message)
        actual = (response.width, response.height)
        if actual != (args.width, args.height):
            raise RuntimeError(
                f'{label} size {actual}, expected {(args.width, args.height)}; '
                'check the settings file loaded by the running scene')
        values = pose(response)
        if not all(math.isfinite(v) for a in values.values() for v in a):
            raise RuntimeError(label + ' returned a non-finite camera pose')
    png = np.frombuffer(scene.image_data_uint8, dtype=np.uint8)
    if png.size == 0:
        raise RuntimeError('Scene PNG is empty')
    image = cv2.imdecode(png, cv2.IMREAD_COLOR)
    if image is None or image.shape != (args.height, args.width, 3):
        raise RuntimeError('Scene PNG could not be decoded to the expected size')
    z = np.asarray(depth.image_data_float, dtype=np.float64)
    if z.size != args.width * args.height:
        raise RuntimeError('Depth array length does not match image size')
    valid = np.isfinite(z) & (z > 0)
    if not valid.any():
        raise RuntimeError('No finite positive planar depth values')
    info = client.simGetCameraInfo(args.camera, vehicle_name=args.vehicle)
    return {
        'schema': 'mstd-airsim-connection-check-v1',
        'status': 'connection_and_image_read_ok',
        'endpoint': {'ip': args.ip, 'port': args.port},
        'camera': args.camera, 'vehicle': args.vehicle,
        'api_versions': versions,
        'width': args.width, 'height': args.height,
        'scene_png_bytes': int(png.size),
        'depth_finite_positive_pixels': int(valid.sum()),
        'depth_total_pixels': int(z.size),
        'depth_min_m': float(z[valid].min()),
        'depth_max_m': float(z[valid].max()),
        'scene_timestamp_raw': int(scene.time_stamp),
        'depth_timestamp_raw': int(depth.time_stamp),
        'scene_pose': pose(scene), 'depth_pose': pose(depth),
        'camera_fov_deg': float(info.fov),
        'notes': [
            'Read-only check; no files saved and no camera motion commanded.',
            'Finite positive depth is a transport check, not a visibility/GT mask.',
            'This check does not certify synchronization, intrinsics or model accuracy.',
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=41451)
    parser.add_argument('--camera', default='0')
    parser.add_argument('--vehicle', default='')
    parser.add_argument('--width', type=int, default=80, help='expected image width')
    parser.add_argument('--height', type=int, default=80, help='expected image height')
    parser.add_argument('--timeout-s', type=positive_float, default=15)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or min(args.width, args.height) <= 0:
        parser.error('valid port and positive image dimensions required')
    try:
        import airsim
        import numpy as np
        import cv2
    except ImportError as exc:
        print(f'[ERROR] {exc}\nActivate the airsim_capture environment and '
              'install the dependencies listed in docs/AIRSIM_SETUP_V01.md.',
              file=sys.stderr)
        return 2
    print(f'[check] {args.ip}:{args.port}, camera={args.camera}, '
          f'expected={args.width}x{args.height}', file=sys.stderr, flush=True)
    try:
        result = check(args, airsim, np, cv2)
    except Exception as exc:
        print(f'[ERROR] {type(exc).__name__}: {exc}\n'
              'Keep Blocks running on the same server. Check its loaded settings, '
              'camera name and RPC port. No camera movement was commanded.',
              file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
