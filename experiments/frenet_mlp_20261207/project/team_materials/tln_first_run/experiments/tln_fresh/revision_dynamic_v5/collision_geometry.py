"""Shared sensor-space vehicle envelope for reference and dynamics validation."""
import numpy as np
from numba import njit
from pathlib import Path
import yaml

# Additional clearance beyond the body and map buffers below. Eight extra
# centimetres excluded narrow but physically clear wall/obstacle passages.
WALL_MARGIN = .04
OBSTACLE_COMFORT = .15
_vehicle = yaml.safe_load((Path(__file__).resolve().parents[3] / 'sim_params.yaml').read_text())
_simulation = yaml.safe_load((Path(__file__).resolve().parents[3] / 'sim.yaml').read_text())
WHEELBASE = float(_vehicle['lf']) + float(_vehicle['lr'])
REAR_LENGTH = float(_vehicle['lr'])
# The unchanged Gym checks environment iTTC around the LiDAR origin using
# wheelbase/2 longitudinal extent. Its front is farther forward than the body.
# Enclose both that sensor collision envelope and the centred physical body.
# Existing point/box/map gap buffers (>=.020 m) also cover the .005 s iTTC
# lookahead at our maximum 3.8 m/s command (<=.019 m along any ray).
LASER_OFFSET = float(_simulation['bridge']['ros__parameters']['scan_distance_to_base_link'])
BACK_LENGTH = float(_vehicle['length']) / 2 + .015
FRONT_LENGTH = max(float(_vehicle['length']) / 2, LASER_OFFSET + WHEELBASE / 2) + .015
HALF_LENGTH = (FRONT_LENGTH + BACK_LENGTH) / 2
CENTER_OFFSET = (FRONT_LENGTH - BACK_LENGTH) / 2
HALF_WIDTH = float(_vehicle['width']) / 2 + .015
LONGITUDINAL_POINTS = np.linspace(-BACK_LENGTH, FRONT_LENGTH, 9)


@njit(cache=True)
def footprint_gaps(st, sdf, origin, res, ob):
    co = np.cos(st[4]); si = np.sin(st[4])
    wall_gap = 3.; obstacle_gap = 3.
    for x in LONGITUDINAL_POINTS:
        for y in [-HALF_WIDTH, 0., HALF_WIDTH]:
            px = st[0]+co*x-si*y; py = st[1]+si*x+co*y
            ix = int(np.floor((px-origin[0])/res))
            iy = sdf.shape[0]-1-int(np.floor((py-origin[1])/res))
            if ix < 0 or iy < 0 or ix >= sdf.shape[1] or iy >= sdf.shape[0]:
                return -1., obstacle_gap
            # Preserve the nearest-cell clearance bound and include the
            # cell-centred interpolated estimate to detect boundary aliasing.
            gx = (px-origin[0])/res-.5
            gy = sdf.shape[0]-1-((py-origin[1])/res-.5)
            x0 = int(np.floor(gx)); y0 = int(np.floor(gy))
            if x0 < 0 or y0 < 0 or x0+1 >= sdf.shape[1] or y0+1 >= sdf.shape[0]:
                return -1., obstacle_gap
            dx = gx-x0; dy = gy-y0
            interpolated = ((1.-dy)*((1.-dx)*sdf[y0,x0]+dx*sdf[y0,x0+1])
                            +dy*((1.-dx)*sdf[y0+1,x0]+dx*sdf[y0+1,x0+1]))
            wall_gap = min(wall_gap, sdf[iy, ix]-.035, interpolated-.035)
    cx = st[0]+co*CENTER_OFFSET; cy = st[1]+si*CENTER_OFFSET
    for b in ob:
        if b[3] < .01:
            dx = b[0]-cx; dy = b[1]-cy
            obstacle_gap = min(obstacle_gap, max(abs(co*dx+si*dy)-HALF_LENGTH,
                                                 abs(-si*dx+co*dy)-HALF_WIDTH)-.020)
            continue
        cb = np.cos(b[2]); sb = np.sin(b[2]); dx = b[0]-cx; dy = b[1]-cy
        dot = co*cb+si*sb; cross = -si*cb+co*sb; half = b[3]
        a = abs(co*dx+si*dy)-HALF_LENGTH-half*(abs(dot)+abs(cross))
        bb = abs(-si*dx+co*dy)-HALF_WIDTH-half*(abs(dot)+abs(cross))
        c = abs(cb*dx+sb*dy)-half-HALF_LENGTH*abs(dot)-HALF_WIDTH*abs(cross)
        d = abs(-sb*dx+cb*dy)-half-HALF_LENGTH*abs(cross)-HALF_WIDTH*abs(dot)
        obstacle_gap = min(obstacle_gap, max(a, bb, c, d)-.025)
    return wall_gap, obstacle_gap
