"""Four labelled cube layers as a standalone SVG, with no drawing dependency."""
def board_svg(board):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 750 255">',
           '<rect width="750" height="255" fill="#f6efd9"/>',
           f'<text x="18" y="23" font-size="17">Qubic — {board.variant}; choose any empty cell</text>']
    for z in range(4):
        left = 40+180*z
        out.append(f'<text x="{left}" y="49" font-size="15">Layer {z+1}</text>')
        for y in range(4):
            for x in range(4):
                color = ('#e0d8bd', '#252b33', '#fdfdfd')[board.points[16*z+4*y+x]]
                out.append(f'<circle cx="{left+32*x}" cy="{73+32*y}" r="12" fill="{color}" stroke="#656565"><title>{chr(97+x)}{y+1}@{z+1}</title></circle>')
    result = board.outcome()
    text = result.result() if result else f'P{board.player} to move; {len(board.legal_moves)} legal placements'
    out.append(f'<text x="18" y="225" font-size="16">{text}</text></svg>')
    return ''.join(out)
