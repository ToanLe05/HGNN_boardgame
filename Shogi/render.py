"""Dependency-free SVG board and both hands; no file writes on import."""
from html import escape
from .rules import HAND_TYPES


def svg(board,cell=52):
    if cell<24: raise ValueError('cell must be >=24')
    width=cell*9+60; height=cell*9+140
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
         '<rect width="100%" height="100%" fill="#faf5e8"/>']
    def text(x,y,label,size=17,color='#222',transform=''):
        out.append(f'<text x="{x}" y="{y}" text-anchor="middle" font-family="sans-serif" font-size="{size}" fill="{color}" {transform}>{escape(label)}</text>')
    for side,y in ((1,26),(0,height-32)):
        hands=' '.join(f'{k}:{n}' for k,n in zip(HAND_TYPES,board.hands[side]))
        text(width/2,y,('Gote  ' if side else 'Sente  ')+hands,16)
    for row in range(9):
        for col in range(9):
            x=30+col*cell; y=56+row*cell; node=(8-row)*9+col
            out.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="#efd7a4" stroke="#6b532d"/>')
            piece=board.pieces.get(node)
            if piece:
                cx=x+cell/2; cy=y+cell/2
                transform=f'transform="rotate(180 {cx} {cy})"' if piece[-1].islower() else ''
                text(cx,cy+6,piece.upper(),22,'#b42721' if piece.startswith('+') else '#222',transform)
        text(15,56+row*cell+cell/2+6,chr(97+row),14)
    for col in range(9): text(30+col*cell+cell/2,49,str(9-col),14)
    text(width/2,height-8,'To move: '+('Sente' if board.turn else 'Gote')+' | move '+board.sfen.split()[3],14)
    return ''.join(out)+'</svg>'
