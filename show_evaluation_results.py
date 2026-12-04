#!/usr/bin/env python3
"""Show measured evaluation results on the desktop; no ROS/control inputs."""

import argparse
import json
import os
from pathlib import Path
import tkinter as tk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    records = json.loads(args.manifest.read_text())
    lookup = {(row['variant'], row['obstacles']): row for row in records}
    audited = sum(json.loads((Path(row['result']).parent / 'sensor_input_audit.json').read_text())['passed']
                  for row in records)
    root = tk.Tk()
    root.title('Berlin · Sensor Evaluation Results')
    root.geometry('1320x650+100+100')
    root.configure(bg='#f5f7fb')
    root.attributes('-topmost', True)
    tk.Label(root, text='센서 모드 평가 결과', font=('Noto Sans CJK KR', 27, 'bold'),
             bg='#f5f7fb', fg='#14213d').pack(anchor='w', padx=30, pady=(20, 0))
    tk.Label(root, text=f'Berlin · seed 2026 · RViz 표시 · 완료 {len(records)}/9 · GT 주행 입력 검사 {audited}/9 통과',
             font=('Noto Sans CJK KR', 15), bg='#f5f7fb', fg='#475569').pack(anchor='w', padx=30, pady=(4, 18))
    table = tk.Frame(root, bg='#dbe3ef')
    table.pack(fill='x', padx=30)
    for column, title in enumerate(('버전', '장애물 1개', '장애물 3개', '장애물 5개')):
        table.columnconfigure(column, weight=1, uniform='column')
        tk.Label(table, text=title, bg='#243b63', fg='white', font=('Noto Sans CJK KR', 18, 'bold'),
                 pady=12).grid(row=0, column=column, sticky='nsew', padx=1, pady=1)
    labels = [('teammate_tln_mpcc', 'TLN + MPCC'), ('teammate_tln_only', 'TLN only'),
              ('teammate_mpcc_only', 'MPCC only')]
    reasons = {'conflict_wall': '벽 충돌', 'conflict_obstacle': '장애물 충돌',
               'time_limit': '시간 제한', 'lap_limit': '10랩 완료'}
    for index, (key, label) in enumerate(labels, 1):
        tk.Label(table, text=label, bg='white', fg='#14213d',
                 font=('Noto Sans CJK KR', 21, 'bold')).grid(row=index, column=0, sticky='nsew', padx=1, pady=1)
        for column, count in enumerate((1, 3, 5), 1):
            row = lookup.get((key, count))
            text = '미실행'
            positive = False
            if row:
                best = '—' if row['best_lap'] is None else f'{row["best_lap"]:.3f}초'
                text = f'{row["laps"]}랩 / {best}\n{reasons.get(row["reason"], row["reason"])}'
                positive = row['laps'] > 0
            tk.Label(table, text=text, bg='#e8f5ee' if positive else '#fff1ef', fg='#163c2b' if positive else '#7f2b2b',
                     font=('Noto Sans CJK KR', 19), pady=18).grid(row=index, column=column, sticky='nsew', padx=1, pady=1)
    tk.Label(root, text='랩 수 = 연속 무충돌 완주 수 · 시간 = 해당 실행의 최고 정상 랩타임',
             font=('Noto Sans CJK KR', 14), bg='#f5f7fb', fg='#475569').pack(anchor='w', padx=30, pady=(18, 3))
    tk.Label(root, text='각 조건 1회 평가. 세 모드 모두 충돌로 종료되어 추가 안정화가 필요합니다.',
             font=('Noto Sans CJK KR', 15, 'bold'), bg='#f5f7fb', fg='#7f2b2b').pack(anchor='w', padx=30)
    tk.Label(root, text=str(args.manifest.parent), font=('Noto Sans CJK KR', 11),
             bg='#f5f7fb', fg='#64748b').pack(anchor='w', padx=30, pady=(10, 0))

    def snapshot():
        root.update_idletasks()
        if args.snapshot:
            from PIL import ImageGrab
            x, y = root.winfo_rootx(), root.winfo_rooty()
            ImageGrab.grab(bbox=(x, y, x+root.winfo_width(), y+root.winfo_height()),
                           xdisplay=os.environ.get('DISPLAY')).save(args.snapshot)
        root.attributes('-topmost', False)

    root.after(1500, snapshot)
    root.mainloop()


if __name__ == '__main__':
    main()
