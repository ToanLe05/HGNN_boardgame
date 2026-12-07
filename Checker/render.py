"""Dependency-free SVG board and full-turn route display for notebooks."""
from .rules import move_path
from .topology import PLAYABLE


def board_svg(board,cell=52):
    margin=24; width=8*cell+2*margin
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {width}" width="{width}" role="img" aria-label="English draughts board">',
           f'<rect width="{width}" height="{width}" fill="#f4efe4"/>']
    for node,piece in enumerate(board.points):
        row,col=divmod(node,8); x=margin+col*cell; y=margin+(7-row)*cell
        fill='#537860' if node in PLAYABLE else '#eee6d3'
        parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}"/>')
        if piece:
            fill='#bc453b' if piece in (1,3) else '#f6f3e9'
            parts.append(f'<circle cx="{x+cell/2}" cy="{y+cell/2}" r="{cell*.38}" fill="{fill}" stroke="#363630" stroke-width="1.5"/>')
            if piece>=3:
                parts.append(f'<circle cx="{x+cell/2}" cy="{y+cell/2}" r="{cell*.26}" fill="none" stroke="#363630" stroke-width="2"/>')
                parts.append(f'<text x="{x+cell/2}" y="{y+cell*.61}" text-anchor="middle" font-size="17" font-weight="bold" fill="#363630">K</text>')
    if board.moves:
        route=[]
        for node in move_path(board.moves[-1]):
            row,col=divmod(node,8); route.append(f'{margin+(col+.5)*cell},{margin+(7-row+.5)*cell}')
        parts.append(f'<polyline points="{" ".join(route)}" fill="none" stroke="#e7b63d" stroke-width="3" stroke-linecap="round" opacity=".8"/>')
    for i in range(8):
        parts.append(f'<text x="{margin+(i+.5)*cell}" y="{width-6}" text-anchor="middle" font-size="13">{chr(97+i)}</text>')
        parts.append(f'<text x="10" y="{margin+(7-i+.6)*cell}" text-anchor="middle" font-size="13">{i+1}</text>')
    parts.append('</svg>'); return ''.join(parts)
