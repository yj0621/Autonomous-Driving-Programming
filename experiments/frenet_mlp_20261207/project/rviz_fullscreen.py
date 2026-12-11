#!/usr/bin/env python3
"""Ask the X11 window manager to fullscreen the next RViz window."""

import argparse
from pathlib import Path
import sys
import time

from Xlib import X, display, error, protocol


def rviz_windows(conn):
    root = conn.screen().root
    clients = root.get_full_property(conn.intern_atom('_NET_CLIENT_LIST'), X.AnyPropertyType)
    if clients is None:
        return {}
    windows = {}
    for window_id in clients.value:
        try:
            window = conn.create_resource_object('window', int(window_id))
            wm_class = window.get_wm_class() or ()
            if any('rviz' in value.lower() for value in wm_class):
                windows[int(window_id)] = window
        except (AttributeError, ValueError, error.BadWindow):
            continue
    return windows


def request_fullscreen(conn, window):
    root = conn.screen().root
    state = conn.intern_atom('_NET_WM_STATE')
    fullscreen = conn.intern_atom('_NET_WM_STATE_FULLSCREEN')
    event = protocol.event.ClientMessage(
        window=window,
        client_type=state,
        data=(32, [1, fullscreen, 0, 1, 0]),
    )
    root.send_event(event, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
    conn.flush()
    for _ in range(30):
        try:
            value = window.get_full_property(state, X.AnyPropertyType)
        except Exception:
            return False
        if value is not None and fullscreen in value.value:
            return True
        time.sleep(0.1)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timeout', type=float, default=60.0)
    parser.add_argument('--ready-file', type=Path)
    args = parser.parse_args()
    conn = display.Display()
    existing = set(rviz_windows(conn))
    if args.ready_file:
        args.ready_file.touch()
    deadline = time.monotonic() + args.timeout
    splash = conn.intern_atom('_NET_WM_WINDOW_TYPE_SPLASH')
    window_type = conn.intern_atom('_NET_WM_WINDOW_TYPE')
    attempted = set()
    try:
        while time.monotonic() < deadline:
            for window_id, window in rviz_windows(conn).items():
                if window_id in existing:
                    continue
                try:
                    kind = window.get_full_property(window_type, X.AnyPropertyType)
                    if kind is not None and splash in kind.value:
                        continue
                    title = window.get_wm_name() or ''
                except error.BadWindow:
                    continue
                attempted.add(window_id)
                if request_fullscreen(conn, window):
                    print(f'RViz fullscreen enabled for X11 window {window_id}: {title}', flush=True)
                    return 0
            time.sleep(0.2)
    finally:
        conn.close()
    if attempted:
        print(f'RViz windows {sorted(attempted)} did not confirm fullscreen before timeout', file=sys.stderr)
    else:
        print('No new RViz main window appeared before timeout', file=sys.stderr)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
