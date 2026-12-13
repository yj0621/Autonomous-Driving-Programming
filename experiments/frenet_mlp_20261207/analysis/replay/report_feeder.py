"""rosbag 재생용 기록판 피더.

원래 주행의 공식 race_result JSON(최종본)을 /clock(재생 시간)에 맞춰 다시 쓴다.
재생 시각까지 끝난 랩·충돌만 포함하므로 race_manager report --watch 창이
원래 주행 때처럼 한 랩씩 갱신된다. 값은 원본 JSON에서만 가져오며 새로 만들지 않는다.
사용법: python3 report_feeder.py <원본 race_result.json> <출력 json>
"""
import copy, json, os, sys, time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock

src, dst = sys.argv[1], sys.argv[2]
final = json.load(open(src))
T0 = final['timing_started_epoch']          # 원래 주행의 타이밍 시작(epoch, bag 시간축과 동일)
END = final.get('finished_at') or final.get('stopped_at')

ends, acc = [], 0.0                          # 각 랩이 끝난 시점(타이밍 시작 기준 초)
for lap in final['laps']:
    acc += lap['time']; ends.append(acc)

def write(data):
    tmp = dst + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f)
    os.replace(tmp, dst)

def view(el):
    if el is not None and END is not None and el >= END:
        return final
    d = copy.deepcopy(final)
    d['finished'] = None; d['finished_at'] = None; d['stopped_at'] = None
    if el is None:
        d['timing_started_epoch'] = None
        n = 0
    else:
        d['timing_started_epoch'] = time.time() - el
        n = sum(1 for t in ends if t <= el)
    laps = final['laps'][:n]
    d['laps'] = laps; d['laps_completed'] = n
    full = [l['time'] for l in laps if not l.get('partial')]
    d['best_lap'] = min(full) if full else None
    d['total_time'] = ends[n - 1] if n else 0.0
    ev = [e for e in final.get('collision_events', []) if el is not None and e.get('elapsed', e.get('t', 1e9)) <= el]
    d['collision_events'] = ev
    d['collisions'] = {k: sum(1 for e in ev if e.get('kind') == k) for k in ('obstacle', 'wall')}
    d['collisions']['total'] = len(ev)
    sess = []
    for s in final.get('sessions', []):
        if s['first_lap'] > n:
            break
        s = dict(s); s['last_lap'] = min(s['last_lap'], n)
        ls = [l['time'] for l in laps if l.get('session') == s['id'] and not l.get('partial')]
        s['lap_count'] = len(ls); s['best_lap'] = min(ls) if ls else None; s['ended_by'] = None
        sess.append(s)
    d['sessions'] = sess
    return d

rclpy.init()
node = Node('replay_report_feeder')
state = {'clock': None}
# rosbag2 player는 /clock을 best-effort로 발행하므로 맞춰야 수신된다
node.create_subscription(Clock, '/clock', lambda m: state.__setitem__('clock', m.clock.sec + m.clock.nanosec * 1e-9), qos_profile_sensor_data)
write(view(None))
while rclpy.ok():
    rclpy.spin_once(node, timeout_sec=0.25)
    c = state['clock']
    write(view(None if c is None or c < T0 else c - T0))
