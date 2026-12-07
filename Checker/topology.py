"""64-square coordinates; only the 32 dark squares are playable."""
import re
PLAYABLE=tuple(i for i in range(64) if (i//8+i%8)%2==0)
PDN_SQUARES=tuple(r*8+c for r in range(8) for c in reversed(range(8)) if (r+c)%2==0)
PDN_INDEX={s:i+1 for i,s in enumerate(PDN_SQUARES)}
def square(name):
    if not isinstance(name,str) or not re.fullmatch(r'[a-h][1-8]',name):raise ValueError('Invalid square')
    return (int(name[1])-1)*8+ord(name[0])-97
def square_name(index):
    if type(index)is not int or not 0<=index<64:raise ValueError('Invalid square')
    return chr(97+index%8)+str(index//8+1)
