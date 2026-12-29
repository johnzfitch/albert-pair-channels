"""w3_single_point.py --- exact rank of the five channel values at one W3 triple
(rem:nonlinear) and of the five channel operators at one pair (rem:covrank).
Runs from this directory; uses albert_exact.py, returns.py, w3_general.py."""
from fractions import Fraction as F
from albert_exact import *
from returns import A1, A26, A52, A273, A324
from w3_general import T1, T2
struct_tensor()
MAPS=[A1,A26,A52,A273,A324]
for tag,T in (("triple 1",T1),("triple 2",T2)):
    cols=[fn(T[0],T[1],T[2]) for fn in MAPS]
    rows=list(map(list,zip(*cols)))   # 27 x 5
    r,piv=rank_and_pivots([list(c) for c in cols])
    print(tag,"single-triple rank of the five channel values over Q:",r)
# payload-linear: five operators z -> A_R(Pi_R(x(x)y), z) at the pair (x,y) of triple 1, as vectors in End
x,y=T1[0],T1[1]
ops=[]
for fn in MAPS:
    cols=[fn(x,y,basis(i)) for i in range(27)]
    ops.append([c for col in cols for c in col])
r,_=rank_and_pivots(ops)
print("rank of the five channel operators at the pair (x1,y1) over Q:",r)
