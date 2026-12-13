# 컨테이너 안(root): run_final_demo.py 복사본에 --mode/--model, 장애물 0 옵션 추가 (비교 실험 전용, 저장소 미반영)
SUB = '/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/submission'
s = open(SUB + '/run_final_demo.py').read()
reps = [
    ("choices=(1, 3, 5)", "choices=(0, 1, 3, 5)"),
    ("    args = ap.parse_args()",
     "    ap.add_argument('--mode', default='frenet-mlp')\n    ap.add_argument('--model', default=None)\n    args = ap.parse_args()"),
    # TLN(student)은 신경망 단독(--raw): 보호 모드의 neural_rollout 경로가 이 브랜치에서 numba 타입 오류로 죽음
    ("'--mode','frenet-mlp',", "'--mode',args.mode,*(['--raw'] if args.mode=='student' else []),*(['--model',args.model] if args.model else []),"),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
s = s.replace('session_evaluation_monitor.py', 'session_evaluation_monitor_cmp.py')
open(SUB + '/run_compare.py', 'w').write(s)
m = open(SUB + '/session_evaluation_monitor.py').read()
assert m.count('choices=(1,3,5)') == 1
open(SUB + '/session_evaluation_monitor_cmp.py', 'w').write(m.replace('choices=(1,3,5)', 'choices=(0,1,3,5)'))
print('run_compare.py ready')
