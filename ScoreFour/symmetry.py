"""Gravity-preserving D4 position keys for data splitting."""
def canonical_key(board):
    """D4 base-plane symmetries preserve gravity; no rotations of z."""
    values=[]
    for swap in (False,True):
        for flip_x in (False,True):
            for flip_y in (False,True):
                b0=b1=0
                for i,p in enumerate(board.points):
                    if not p:continue
                    x,y,z=i%4,(i//4)%4,i//16
                    if swap:x,y=y,x
                    if flip_x:x=3-x
                    if flip_y:y=3-y
                    bit=1<<(16*z+4*y+x)
                    if p==1:b0|=bit
                    else:b1|=bit
                values.append((b0<<64)|b1)
    return min(values),board.turn

