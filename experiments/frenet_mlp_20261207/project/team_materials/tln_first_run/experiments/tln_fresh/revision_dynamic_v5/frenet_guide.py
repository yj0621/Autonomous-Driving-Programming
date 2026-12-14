"""Map-connected lateral DP reference; beam search enforces the actual vehicle path."""
import numpy as np
from numba import njit
from collision_geometry import WALL_MARGIN, OBSTACLE_COMFORT, footprint_gaps
GRID=np.arange(-1.5,1.5001,.05)
WALL_COMFORT_CLEARANCE=.30
WALL_COMFORT_WEIGHT=40.
@njit(cache=True)
def footprint(x,y,yaw,sdf,origin,res,obs):
 state=np.zeros(7);state[0]=x;state[1]=y;state[4]=yaw
 wall,obstacle=footprint_gaps(state,sdf,origin,res,obs)
 return wall>=WALL_MARGIN and obstacle>=0.
@njit(cache=True)
def obstacle_comfort(x,y,yaw,sdf,origin,res,obs):
 state=np.zeros(7);state[0]=x;state[1]=y;state[4]=yaw
 _,gap=footprint_gaps(state,sdf,origin,res,obs)
 return 20.*max(0.,OBSTACLE_COMFORT-gap)**2
@njit(cache=True)
def wall_comfort(x,y,yaw,sdf,origin,res,obs):
 state=np.zeros(7);state[0]=x;state[1]=y;state[4]=yaw
 gap,_=footprint_gaps(state,sdf,origin,res,obs)
 return WALL_COMFORT_WEIGHT*max(0.,WALL_COMFORT_CLEARANCE-gap)**2
@njit(cache=True)
def search(road,normal,initial,yaw,d0,sdf,origin,res,obs):
 n=len(road);m=len(GRID);cost=np.full((n,m,7),np.inf);back=np.full((n,m,7),-1,np.int16);j0=np.argmin(np.abs(GRID-d0))
 # Align the lattice with the measured initial lateral offset. Rounding d0 to
 # a fixed grid can otherwise invent an abrupt heading at the first edge.
 grid=GRID+(d0-GRID[j0])
 for di in range(7):
  j=j0+di-3
  if j<0 or j>=m:continue
  p=road[1]+normal[1]*grid[j];angle=np.arctan2(p[1]-initial[1],p[0]-initial[0]);error=(angle-yaw+np.pi)%(2*np.pi)-np.pi
  if abs(error)>.4:continue
  if not footprint(p[0],p[1],angle,sdf,origin,res,obs):continue
  cost[1,j,di]=(.15*grid[j]*grid[j]+.4*error*error
                +obstacle_comfort(p[0],p[1],angle,sdf,origin,res,obs)
                +wall_comfort(p[0],p[1],angle,sdf,origin,res,obs))
 for k in range(1,n-1):
  for j in range(m):
   for di in range(7):
    old=cost[k,j,di]
    if not np.isfinite(old):continue
    jp=j-(di-3)
    if jp<0 or jp>=m:continue
    a=road[k-1]+normal[k-1]*grid[jp]
    if k==1:a=initial
    b=road[k]+normal[k]*grid[j]
    for nd in range(7):
     jj=j+nd-3
     if jj<0 or jj>=m:continue
     c=road[k+1]+normal[k+1]*grid[jj];u=b-a;v=c-b;den=np.sqrt((u@u)*(v@v)*((u+v)@(u+v)));curvature=2*(u[0]*v[1]-u[1]*v[0])/max(den,1e-8)
     if abs(curvature)>1.12:continue
     heading=np.arctan2(v[1],v[0])-.5*np.arctan(.3302*curvature)
     if not footprint(c[0],c[1],heading,sdf,origin,res,obs):continue
     middle=(b+c)*.5
     if not footprint(middle[0],middle[1],heading,sdf,origin,res,obs):continue
     value=(old+.10*grid[jj]**2+.10*curvature**2+.12*(nd-di)**2
            +obstacle_comfort(c[0],c[1],heading,sdf,origin,res,obs)
            +wall_comfort(c[0],c[1],heading,sdf,origin,res,obs)
            +wall_comfort(middle[0],middle[1],heading,sdf,origin,res,obs))
     if value<cost[k+1,jj,nd]:cost[k+1,jj,nd]=value;back[k+1,jj,nd]=di
 last=n-1
 while last>1 and not np.isfinite(cost[last]).any():last-=1
 flat=np.argmin(cost[last]);j=flat//7;di=flat%7
 if last<2 or not np.isfinite(cost[last,j,di]):return np.zeros(0),False
 result=np.zeros(last+1);result[-1]=grid[j]
 for k in range(last,1,-1):
  previous=back[k,j,di];j-=di-3;di=previous;result[k-1]=grid[j]
 result[0]=d0;return result,True
class FrenetGuide:
 def __init__(self,w):self.w=w
 def plan(self,state,obstacles,s):
  w=self.w;ss=s+np.arange(0,9.01,.25);road=w.xy(ss);normal=w.normal(ss);d0=float(np.dot(state[:2]-road[0],normal[0]));obs=np.array([[b['x'],b['y'],b.get('theta',0.),b.get('half_size',.15)] for b in obstacles],float).reshape(-1,4);d,ok=search(road,normal,state[:2],float(state[4]),d0,w.signed,np.array(w.mapcfg['origin'][:2]),w.mapcfg['resolution'],obs);return ss[:len(d)],d,ok
