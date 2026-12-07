"""Small SVG renderer for notebooks, with no graphics dependency."""
from .rules import COLUMNS,PASS,parse_point


def board_svg(board,cell=28):
    size=board.size; margin=cell; width=cell*(size+1)
    items=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {width}" width="{min(width,640)}" role="img" aria-label="Go board">',
           f'<rect width="{width}" height="{width}" fill="#dfb978"/>']
    low=margin; high=margin+(size-1)*cell
    for index in range(size):
        pos=margin+index*cell
        items.append(f'<path d="M {low} {pos} H {high} M {pos} {low} V {high}" stroke="#55432b" stroke-width="1"/>')
        items.append(f'<text x="{pos}" y="{width-6}" text-anchor="middle" font-size="11">{COLUMNS[index]}</text>')
        items.append(f'<text x="10" y="{pos+4}" text-anchor="middle" font-size="11">{size-index}</text>')
    stars={9:(2,4,6),13:(3,6,9),19:(3,9,15)}.get(size,())
    for row in stars:
        for col in stars:
            items.append(f'<circle cx="{margin+col*cell}" cy="{margin+row*cell}" r="2" fill="#55432b"/>')
    for node,color in enumerate(board.points):
        if not color: continue
        row,col=divmod(node,size); x=margin+col*cell; y=margin+(size-1-row)*cell
        fill='#171717' if color==1 else '#fafafa'
        items.append(f'<circle cx="{x}" cy="{y}" r="{cell*.44}" fill="{fill}" stroke="#444"/>')
    if board.moves and board.moves[-1]!=PASS:
        node=parse_point(board.moves[-1],size)
        if board.points[node]:
            row,col=divmod(node,size)
            items.append(f'<circle cx="{margin+col*cell}" cy="{margin+(size-1-row)*cell}" r="3" fill="#db493d"/>')
    items.append('</svg>')
    return ''.join(items)
