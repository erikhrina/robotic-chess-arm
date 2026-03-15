import io
import zstandard as zstd
import chess.pgn
import chess

def iter_pgn_games_from_zst(path, *, encoding="utf-8", errors="replace"):
    """
    Yields chess.pgn.Game objects from a .pgn.zst file without fully decompressing to disk.
    """
    with open(path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding=encoding, errors=errors, newline="")
            while True:
                game = chess.pgn.read_game(text)
                if game is None:
                    break
                yield game

def game_to_uci(game):
    return " ".join(move.uci() for move in game.mainline_moves())

def iter_board(game):
    board = game.board()
    yield board
    for move in game.mainline_moves():
        board.push(move)
        yield board

path = "../robotic-chess_data/lichess_db_standard_rated_2017-02.pgn.zst"
n = 0
for game in iter_pgn_games_from_zst(path):
    n += 1

    for board in iter_board(game):
        print(board)
        print('-' * 20)

    # print("White elo:", game.headers.get("WhiteElo"))
    # print("Black elo:", game.headers.get("BlackElo"))
    # print(game_to_uci(game))
    # print()

    if n + 1 > 5:
        break