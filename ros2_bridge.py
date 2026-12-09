"""Optional ROS 2 read-only telemetry bridge. No actuator interfaces."""
import argparse
import json
import urllib.request

from llm_advisor import NoRedirect

MAX_STATE_BYTES=524288
TOPIC='/digital_dna/simulated_state'


def telemetry(state):
    if not isinstance(state,dict) or state.get('mode')!='simulation' or state.get('actuation') is not False:
        raise ValueError('Simulation state required')
    pose=state['pose']
    if any(type(pose[k]) is not int or not 0<=pose[k]<11 for k in ('x','y')):
        raise ValueError('Invalid virtual pose')
    if type(state['step']) is not int or state['step']<0:
        raise ValueError('Invalid tick')
    return {'version':state['version'],'mode':'simulation','step':state['step'],
            'pose':pose,'energy':state['energy'],'actuation':False}


def fetch_telemetry(port=8765):
    if type(port) is not int or not 1<=port<=65535:
        raise ValueError('Invalid loopback port')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(f'http://127.0.0.1:{port}/api/state',timeout=2) as response:
        raw=response.read(MAX_STATE_BYTES+1)
    if len(raw)>MAX_STATE_BYTES:
        raise ValueError('State too large')
    return telemetry(json.loads(raw))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    if not 1<=args.port<=65535:
        parser.error('Invalid port')
    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String
    except ImportError:
        parser.error('ROS 2 environment required; source its setup script first')
    rclpy.init(args=[])
    node=Node('digital_dna_simulation_bridge')
    pub=node.create_publisher(String,TOPIC,10)
    def publish():
        try:
            state=fetch_telemetry(args.port)
            msg=String()
            msg.data=json.dumps(state,allow_nan=False)
            pub.publish(msg)
        except (OSError,ValueError,TypeError,KeyError):
            node.get_logger().warning('Simulation telemetry unavailable')
    timer=node.create_timer(1.,publish)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_timer(timer)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=='__main__':
    main()
