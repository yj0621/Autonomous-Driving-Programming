"""Project a neural command onto locally brake-feasible actuator commands."""
import numpy as np
from numba import njit

from collision_geometry import footprint_gaps
from physics import step


@njit(cache=True)
def braking_clearance(state, previous_steer, steer, speed, params, sdf, origin, res,
                      obstacles, wall_floor, obstacle_floor):
    """Check one control period followed by braking at the same steering."""
    forecast = state.copy()
    margin = 3.
    for tick in range(100):
        delta = previous_steer if tick < 2 else steer
        forecast = step(forecast, delta, speed if tick < 10 else 0., params)
        if tick % 2 == 1:
            wall, obstacle = footprint_gaps(forecast, sdf, origin, res, obstacles)
            margin = min(margin, wall-wall_floor, obstacle-obstacle_floor)
            if margin < 0.:
                return False, tick, margin
        if tick >= 9 and forecast[3] <= .025:
            return True, tick, margin
    return False, 100, margin


@njit(cache=True)
def project_command(proposed, state, previous, params, sdf, origin, res, obstacles):
    wall, obstacle = footprint_gaps(state, sdf, origin, res, obstacles)
    # Tight observations can already violate the buffer. Permit escape only
    # along commands that do not worsen that initial estimated clearance.
    wall_floor = min(0., wall)-1e-6
    obstacle_floor = min(0., obstacle)-1e-6
    args = (params, sdf, origin, res, obstacles, wall_floor, obstacle_floor)
    ok, _, margin = braking_clearance(state, previous[0], proposed[0], proposed[1], *args)
    if ok:
        return proposed, 0, margin

    low = max(-.36, previous[0]-.075)
    high = min(.36, previous[0]+.075)
    best = np.array([proposed[0], 0.])
    best_cost = 1e20
    best_ticks = -1
    best_margin = -1e20
    for delta in np.array([proposed[0], low, high, previous[0],
                           (low+proposed[0])*.5, (high+proposed[0])*.5]):
        for fraction in (1., .85, .70, .50, .25, 0.):
            speed = proposed[1]*fraction
            cost = ((delta-proposed[0])/.075)**2 + 1.5*(1.-fraction)**2
            if cost >= best_cost:
                continue
            ok, ticks, margin = braking_clearance(state, previous[0], delta, speed, *args)
            if ok:
                best[:] = (delta, speed)
                best_cost, best_margin = cost, margin
            elif fraction == 0. and best_cost == 1e20:
                if ticks > best_ticks or (ticks == best_ticks and margin > best_margin):
                    best[:] = (delta, 0.)
                    best_ticks, best_margin = ticks, margin
    return best, 1 if best_cost < 1e20 else 2, best_margin


@njit(cache=True)
def sequence_clearance(plan, state, previous, params, sdf, origin, res, obstacles,
                       wall_floor, obstacle_floor, scale, lookahead=4):
    """Simulate a prefix of neural commands followed by a reachable stop."""
    forecast = state.copy()
    steer = previous[0]
    q0 = steer
    q1 = steer
    margin = 3.
    for tick in range(120):
        if tick % 10 == 0 and tick < lookahead*10:
            desired = plan[tick//10,0]
            steer = min(max(desired,max(-.36,steer-.075)),min(.36,steer+.075))
        speed = min(5.,max(0.,plan[tick//10,1]*scale)) if tick < lookahead*10 else 0.
        forecast = step(forecast,q0,speed,params)
        q0,q1 = q1,steer
        if tick % 2 == 1:
            wall, obstacle = footprint_gaps(forecast,sdf,origin,res,obstacles)
            margin = min(margin,wall-wall_floor,obstacle-obstacle_floor)
            if margin < 0.:
                return False,margin
        if tick >= lookahead*10-1 and forecast[3] <= .025:
            return True, margin
    return False,margin


@njit(cache=True)
def acceleration_limited_plan(plan, current_speed, max_deceleration, max_acceleration=100.):
    """Limit braking slew while preserving the policy's requested acceleration."""
    result = plan.copy()
    speed = max(0., current_speed)
    for k in range(len(result)):
        lower = max(0., speed - max_deceleration * .1)
        upper = min(5., speed + max_acceleration * .1)
        result[k, 1] = min(upper, max(lower, result[k, 1]))
        speed = result[k, 1]
    return result


@njit(cache=True)
def project_sequence(proposal, plan, state, previous, params, sdf, origin, res, obstacles, lookahead=4):
    wall, obstacle = footprint_gaps(state,sdf,origin,res,obstacles)
    if min(wall, obstacle) < 0.:
        # Braking can start in an already-overlapping estimate. A new
        # forward command cannot inherit that overlap as clearance credit.
        stop = np.array([proposal[0], 0.])
        action, _, _ = project_command(stop, state, previous, params, sdf, origin, res, obstacles)
        return action, 2, min(wall, obstacle)
    args = (state,previous,params,sdf,origin,res,obstacles,
            max(0.,min(.015,wall)-1e-6),max(0.,min(.025,obstacle)-1e-6))
    ok, margin = sequence_clearance(plan,*args,1.,lookahead)
    if ok:
        return proposal,0,margin

    best = np.array([proposal[0],0.])
    best_cost = 1e20
    best_margin = margin
    # When an unconstrained forecast is unsafe, first search for a gradual
    # deceleration schedule that the same swept-footprint check accepts.
    # This keeps the safety invariant while avoiding a one-cycle speed drop.
    for offset in (0.,-.035,.035,-.075,.075):
        candidate = plan.copy()
        for k in range(len(candidate)):
            candidate[k,0] += offset * max(0.,1.-k/4.)
        steering = min(max(candidate[0,0],max(-.36,previous[0]-.075)),
                       min(.36,previous[0]+.075))
        for deceleration in (1.5, 2.4, 3.5):
            limited = acceleration_limited_plan(candidate, state[3], deceleration)
            safe, smooth_margin = sequence_clearance(limited,*args,1.,lookahead)
            if safe:
                comfort_cost = (offset/.075)**2 + .12*(deceleration-1.5)**2
                if comfort_cost < best_cost:
                    best[:] = (steering, limited[0,1])
                    best_cost,best_margin = comfort_cost,smooth_margin
        ok, margin = sequence_clearance(candidate,*args,1.,lookahead)
        if ok:
            scale = 1.
        else:
            ok, low_margin = sequence_clearance(candidate,*args,0.,lookahead)
            if not ok:
                continue
            low, high = 0.,1.
            for _ in range(7):
                middle = .5*(low+high)
                feasible, trial_margin = sequence_clearance(candidate,*args,middle,lookahead)
                if feasible:
                    low, low_margin = middle, trial_margin
                else:
                    high = middle
            scale, margin = low, low_margin
        first_drop = max(0., state[3] - candidate[0, 1]*scale)
        cost = (offset/.075)**2 + 1.5*(1.-scale)**2 + .2*(first_drop/.2)**2
        if cost < best_cost:
            best[:] = (steering,min(5.,max(0.,candidate[0,1]*scale)))
            best_cost,best_margin = cost,margin
    if best_cost < 1e20:
        return best,1,best_margin
    stop = np.array([proposal[0],0.])
    action,_,margin = project_command(stop,state,previous,params,sdf,origin,res,obstacles)
    return action,2,margin
