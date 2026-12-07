"""Dependency-free SVG preview of native board cells and both goal pairs."""
from html import escape
from math import cos,sin,pi,sqrt
def board_svg(board):
    n=board.size;radius=13;dx=sqrt(3)*radius;dy=1.5*radius
    width=int((1.5*n+1)*dx+70);height=int(n*dy+100)
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
         '<rect width="100%" height="100%" fill="#f4e7c5"/>',
         '<text x="20" y="22" font-size="14">P1: top–bottom (red); P2: left–right (blue)</text>']
    for r in range(n):
        for c in range(n):
            x=40+dx*(c+.5*r);y=50+dy*r;p=board.points[r*n+c]
            vertices=' '.join(f'{x+radius*cos((60*k-30)*pi/180):.2f},{y+radius*sin((60*k-30)*pi/180):.2f}' for k in range(6))
            color=('#fff7df','#b63734','#3269a4')[p]
            out.append(f'<polygon points="{vertices}" fill="{color}" stroke="#74664c"><title>{chr(97+c)}{r+1}</title></polygon>')
    label='P1' if board.turn else 'P2';result=board.outcome()
    out.append(f'<text x="20" y="{height-20}" font-size="14">{escape(result.result() if result else label+" to move")}</text></svg>')
    return ''.join(out)
