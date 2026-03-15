import pygame, chess
import numpy as np
import tensorflow as tf
from pathlib import Path
import json

from engine import ChessEngine

scores = []
with open("Model/similar_positions.jsonl") as f:
    for line in f:
        scores.append(json.loads(line)["value"])

positions = []
with open("Model/similar_positions.jsonl") as f:
    for line in f:
        positions.append(json.loads(line)["fen"])

# print average score
print(f"Average score: {np.mean(scores):.3f}")
print(f"Max score: {np.max(scores):.3f}")
print(f"Min score: {np.min(scores):.3f}")

black_to_move = sum(1 for fen in positions if fen.split()[1] == "b")
white_to_move = len(positions) - black_to_move
print("White to move:", white_to_move, "Black to move:", black_to_move)