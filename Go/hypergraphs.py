"""Singletons, stone strings and string-plus-liberty hyperedges."""
import torch
from .rules import Board
def go_hyperedges(board):
    edges=[(i,) for i in range(board.size**2)]
    for stones,liberties in board.groups:edges.extend([tuple(sorted(stones)),tuple(sorted(stones|liberties))])
    return tuple(edges)
def create_go_hyperedges(board=None):
    board=Board() if board is None else board;edges=go_hyperedges(board);h=torch.zeros((board.size**2,len(edges)))
    for i,e in enumerate(edges):h[list(e),i]=1
    return h
