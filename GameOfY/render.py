"""SVG graph, stones and goal-edge badges for either Y geometry."""
from html import escape
def board_svg(board):
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 660">',
         '<rect width="620" height="660" fill="#faf3df"/>',
         '<text x="20" y="24" font-size="17">Y: connect all three sides with ONE component</text>']
    xy=[(55+510*x,55+510*y) for x,y in board.xy]
    for i,ns in enumerate(board.neighbors):
        for j in ns:
            if j>i:
                x,y=xy[i];u,v=xy[j];out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="#9b927c"/>')
    for i,p in enumerate(board.points):
        x,y=xy[i];fill=('#f3ead0','#25282b','#ffffff')[p];mask=board.edge_masks[i]
        out.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{fill}" stroke="#393939"><title>{board.names[i]}</title></circle>')
        ring=0
        for bit,color in ((1,'#ca3c3c'),(2,'#2d73ad'),(4,'#448348')):
            if mask&bit:
                out.append(f'<circle cx="{x}" cy="{y}" r="{12+3*ring}" fill="none" stroke="{color}"/>');ring+=1
    result=board.outcome();text=result.result() if result else f'P{board.player} to move'
    out.append(f'<text x="20" y="610" font-size="17">{escape(board.variant)}; {len(board.points)} cells; {escape(text)}</text>')
    out.append('<text x="20" y="638" font-size="14">Boundary rings mark goal sides; corner cells belong to TWO sides.</text></svg>')
    return ''.join(out)
