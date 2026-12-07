"""SVG of the indexed board graph; no font or plotting dependency."""
from .topology import XY,EDGES
def svg(board):
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="480" height="520" viewBox="0 0 480 520"><rect width="480" height="520" fill="#faf4e5"/>']
    pos=lambda i:(240+XY[i][0]*62,235-XY[i][1]*62)
    for a,b in EDGES:
        x,y=pos(a);u,v=pos(b)
        if a>=9 and b>=9:
            out.append(f'<path d="M{x},{y} A186,186 0 0,{0 if (a,b)==(9,20) else 1} {u},{v}" fill="none" stroke="#857455" stroke-width="2"/>')
        else:out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="#857455" stroke-width="2"/>')
    for i,p in enumerate(board.points):
        x,y=pos(i);color=('#fcf9ef','#c44b45','#3670a5')[p]
        out.append(f'<circle cx="{x}" cy="{y}" r="15" fill="{color}" stroke="#403f38"/><text x="{x}" y="{y+4}" text-anchor="middle" font-size="12" fill="{"white" if p else "black"}">{i}</text>')
    out.append(f'<text x="240" y="470" text-anchor="middle" font-size="18">Watermelon Chess | P{board.player} to move</text><text x="240" y="495" text-anchor="middle" font-size="14">P1: {board.points.count(1)} | P2: {board.points.count(2)} | ply {len(board.moves)}</text></svg>')
    return ''.join(out)
