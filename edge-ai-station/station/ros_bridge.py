"""Optional ROS 2 side: everything the station sees is also published as ROS topics.

    /joint_states            sensor_msgs/JointState  Robot Mirror arm angles (~30 Hz)
    /edge_ai/people          std_msgs/String (JSON)  pose keypoints per person
    /edge_ai/detections      std_msgs/String (JSON)  NanoOWL boxes + distance
    /edge_ai/caption         std_msgs/String         what the VLM said

With robot_state_publisher + the URDF from /robot.urdf, RViz or Foxglove shows the
same robot the browser shows. If rclpy is not importable (ROS not sourced), the
bridge is a no-op and the station runs exactly the same.
"""
import json
import threading
import time

RATES = {}          # topic -> messages/s, shown in the UI
_counts = {}
_last = time.time()


class _Null:
    available = False

    def joint_state(self, names, positions):
        _tick("/joint_states")

    def json(self, topic, obj):
        _tick(topic)

    def text(self, topic, s):
        _tick(topic)


def _tick(topic):
    global _last
    _counts[topic] = _counts.get(topic, 0) + 1
    now = time.time()
    if now - _last >= 1.0:
        for k in list(_counts):
            RATES[k] = round(_counts[k] / (now - _last), 1)
            _counts[k] = 0
        _last = now


class _Ros(_Null):
    available = True

    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        rclpy.init()
        self._JointState, self._String = JointState, String
        self.node = Node("edge_ai_station")
        self._pubs = {}
        self._js = self.node.create_publisher(JointState, "/joint_states", 10)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def _pub(self, topic):
        if topic not in self._pubs:
            self._pubs[topic] = self.node.create_publisher(self._String, topic, 10)
        return self._pubs[topic]

    def joint_state(self, names, positions):
        m = self._JointState()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.name = list(names)
        m.position = [float(p) for p in positions]
        self._js.publish(m)
        _tick("/joint_states")

    def json(self, topic, obj):
        self._pub(topic).publish(self._String(data=json.dumps(obj)))
        _tick(topic)

    def text(self, topic, s):
        self._pub(topic).publish(self._String(data=s))
        _tick(topic)


def make():
    try:
        b = _Ros()
        print("[ros] ROS 2 bridge up: /joint_states /edge_ai/*", flush=True)
        return b
    except Exception as e:  # noqa: BLE001
        print(f"[ros] ROS 2 not available ({e}); running without topics", flush=True)
        return _Null()
