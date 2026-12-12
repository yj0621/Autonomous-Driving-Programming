"""Forward-only kinematic connector for states off the lateral DP lattice.

This expands the same guide's initial-state connectivity; it is not a second
drive controller. Every resulting reference is still validated by MPCC using
the shared collision envelope and the measured scan.
"""
import numpy as np
from numba import njit
from collision_geometry import footprint_gaps, WALL_MARGIN, WHEELBASE, REAR_LENGTH, OBSTACLE_COMFORT


@njit(cache=True)
def advance_center(x, y, yaw, curvature, distance):
    # The connector's nominal speed is .9 m/s, where the vehicle model uses
    # centre slip. MPCC separately checks the exact low-speed transition and
    # steering dynamics before issuing any command.
    beta = np.arctan(REAR_LENGTH*curvature)
    yaw_curve = curvature*np.cos(beta)
    middle = yaw+beta+.5*distance*yaw_curve
    return (x+distance*np.cos(middle), y+distance*np.sin(middle),
            yaw+distance*yaw_curve)


PREFERRED_WALL_CLEARANCE = .10


@njit(cache=True)
def search(state, road, sdf, origin, resolution, obstacles, curvature_merge, wall_floor):
    width = 128
    depth = 40
    states = np.zeros((depth+1,width,5))  # x,y,yaw,curvature,route index
    costs = np.full((depth+1,width),np.inf)
    parents = np.full((depth+1,width),-1,np.int64)
    states[0,0,:3] = np.array([state[0],state[1],state[4]])
    states[0,0,3] = np.tan(state[2])/WHEELBASE
    costs[0,0] = 0.
    count = 1
    # Near standstill the wheels can be prepared without translating the car.
    # Explore those initial steering states; MPCC validates the actual steering
    # slew and must select a safe stop until the preparation is feasible.
    if abs(state[3])<.2:
        actual=states[0,0,3]
        count=7
        for i in range(count):
            states[0,i,:3]=np.array([state[0],state[1],state[4]])
            states[0,i,3]=-1.1+2.2*i/(count-1)
            costs[0,i]=.02*(states[0,i,3]-actual)**2
    last = 0
    for layer in range(1,depth+1):
        candidates = np.zeros((width*7,5))
        scores = np.full(width*7,np.inf)
        ancestry = np.zeros(width*7,np.int64)
        size = 0
        for i in range(count):
            old = states[layer-1,i]
            for change in (-.6,-.4,-.2,0.,.2,.4,.6):
                curvature = min(1.10,max(-1.10,old[3]+change))
                x,y,yaw = old[0],old[1],old[2]
                valid = True
                wall = 3.
                obstacle = 3.
                edge_obstacle = 3.
                for sub in range(3):
                    x,y,yaw = advance_center(x,y,yaw,curvature,.05)
                    probe = np.array([x,y,0.,0.,yaw,0.,0.])
                    wall,obstacle = footprint_gaps(probe,sdf,origin,resolution,obstacles)
                    edge_obstacle = min(edge_obstacle,obstacle)
                    if wall < wall_floor or obstacle < 0.:
                        valid=False
                        break
                if not valid:
                    continue
                nearest = 0.
                road_yaw = road[0,2]
                distance = 1e10
                # Project onto road segments, not discrete waypoint centres.
                # Quantized progress used to reorder/prune steering branches
                # when the same preview shifted by a few centimetres.
                for j in range(max(0,int(old[4])-5),min(len(road)-1,int(old[4])+14)):
                    dx=road[j+1,0]-road[j,0];dy=road[j+1,1]-road[j,1]
                    alpha=min(1.,max(0.,((x-road[j,0])*dx+(y-road[j,1])*dy)/
                                        max(dx*dx+dy*dy,1e-10)))
                    d=(x-road[j,0]-alpha*dx)**2+(y-road[j,1]-alpha*dy)**2
                    if d<distance:
                        distance=d;nearest=j+alpha
                        turn=(road[j+1,2]-road[j,2]+np.pi)%(2*np.pi)-np.pi
                        road_yaw=road[j,2]+alpha*turn
                if distance>4.:
                    continue
                heading = (yaw-road_yaw+np.pi)%(2*np.pi)-np.pi
                score = (costs[layer-1,i]+.20*distance+.06*heading*heading
                         +.015*curvature*curvature+.04*change*change
                         +4.*max(0.,.20-wall)**2
                         +4.*max(0.,OBSTACLE_COMFORT-edge_obstacle)**2
                         -1.2*.10*(nearest-old[4]))
                candidates[size] = np.array([x,y,yaw,curvature,float(nearest)])
                scores[size] = score
                ancestry[size] = i
                size+=1
        if size==0:
            break
        order = np.argsort(scores[:size])
        count=0
        for index in order:
            candidate=candidates[index]
            duplicate=False
            for kept in range(count):
                other=states[layer,kept]
                if (abs(candidate[0]-other[0])<.07 and abs(candidate[1]-other[1])<.07
                    and abs(candidate[2]-other[2])<.12 and abs(candidate[3]-other[3])<curvature_merge):
                    duplicate=True
                    break
            if duplicate:
                continue
            states[layer,count]=candidate
            costs[layer,count]=scores[index]
            parents[layer,count]=ancestry[index]
            count+=1
            if count==width:
                break
        last=layer
    if last<4:
        return np.empty((0,3))
    index=int(np.argmin(costs[last]))
    path=np.empty((last+1,3))
    for layer in range(last,-1,-1):
        path[layer]=states[layer,index,:3]
        index=parents[layer,index]
    return path


@njit(cache=True)
def connect(state, road, sdf, origin, resolution, obstacles, wall_floor=WALL_MARGIN):
    path=search(state,road,sdf,origin,resolution,obstacles,.25,wall_floor)
    if len(path)<41:
        # Coarse merging spreads the fixed beam across distinct positions.
        # When it loses connectivity, refine steering resolution: adjacent
        # .2 /m branches can share a pose but have different reachable exits.
        refined=search(state,road,sdf,origin,resolution,obstacles,.10,wall_floor)
        if len(refined)>len(path):path=refined
    return path
