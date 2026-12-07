"""Dependency-free SVG for the 91-cell hex board, queens and capture flags."""
from math import cos,sin,pi
from .rules import endpoints
from .topology import XY,RINGS,CENTER


def board_svg(board,show_sites=True):
    scale=25; margin=28
    xs=[p[0]*scale for p in XY]; ys=[-p[1]*scale for p in XY]
    lo_x,lo_y=min(xs)-margin,min(ys)-margin
    width,height=max(xs)-min(xs)+2*margin,max(ys)-min(ys)+2*margin
    radius=scale*.96
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{lo_x} {lo_y} {width} {height}" width="620" role="img" aria-label="Agon hex board">']
    for site,(x,y) in enumerate(zip(xs,ys)):
        polygon=' '.join(f'{x+radius*cos(pi/6+k*pi/3):.3f},{y+radius*sin(pi/6+k*pi/3):.3f}' for k in range(6))
        fill=('#f1d8a0','#dfb582')[RINGS[site]%2]
        parts.append(f'<polygon points="{polygon}" fill="{fill}" stroke="#786449" stroke-width=".8"/>')
        piece=board.points[site]
        if site==CENTER: parts.append(f'<text x="{x}" y="{y+6}" text-anchor="middle" font-size="19" fill="#ab4c3c">★</text>')
        if piece:
            fill='#f8f5ed' if piece in (1,3) else '#303a4d'
            parts.append(f'<circle cx="{x}" cy="{y}" r="{scale*.63}" fill="{fill}" stroke="#594f40"/>')
            if piece>=3:
                ink='#303a4d' if piece==3 else '#fff'
                parts.append(f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="14" font-weight="bold" fill="{ink}">Q</text>')
            if site in board.captured:
                parts.append(f'<circle cx="{x}" cy="{y}" r="{scale*.7}" fill="none" stroke="#d34236" stroke-width="3"/>')
        if show_sites: parts.append(f'<text x="{x}" y="{y+radius*.83}" text-anchor="middle" font-size="7" fill="#6c5741">{site}</text>')
    if board.moves:
        _,target=endpoints(board.moves[-1]); x,y=xs[target],ys[target]
        parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="#e2a020"/>')
    parts.append('</svg>')
    return ''.join(parts)
