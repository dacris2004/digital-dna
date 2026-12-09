"""Bounded virtual grid simulator; never a physical motion interface."""
from dataclasses import dataclass

DIRECTIONS={'A':(0,-1),'B':(1,0),'C':(0,1),'D':(-1,0),'rest':(0,0)}


@dataclass
class Pose:
    x: int = 5
    y: int = 5
    blocked: bool = False

    def advance(self,action):
        if action not in DIRECTIONS:
            raise ValueError('Unknown virtual action')
        dx,dy=DIRECTIONS[action]
        x,y=self.x+dx,self.y+dy
        self.blocked=not (0<=x<11 and 0<=y<11)
        if not self.blocked:
            self.x,self.y=x,y
