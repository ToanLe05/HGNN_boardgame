"""Dependency-free SVG: four horizontal layers of the 4x4x4 cube."""
def board_svg(board):
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 730 265">',
         '<rect width="730" height="265" fill="#f6efd9"/>',
         '<text x="18" y="23" font-size="17">Score Four — four horizontal layers, gravity from z=0 upward</text>']
    for z in range(4):
        left=30+178*z;out.append(f'<text x="{left}" y="49" font-size="15">z={z}</text>')
        for y in range(4):
            for x in range(4):
                i=16*z+4*y+x;cx=left+32*x;cy=73+32*y;color=('#e0d8bd','#252b33','#fdfdfd')[board.points[i]]
                out.append(f'<circle cx="{cx}" cy="{cy}" r="12" fill="{color}" stroke="#656565"><title>{chr(97+x)}{y+1}, level{z}</title></circle>')
    result=board.outcome();text=result.result() if result else f'P{board.player} to move; {len(board.legal_moves)} legal columns'
    out.append(f'<text x="18" y="224" font-size="16">{text}</text><text x="18" y="249" font-size="14">P1 dark; P2 white. Choose a column; landing height is automatic.</text></svg>')
    return ''.join(out)
