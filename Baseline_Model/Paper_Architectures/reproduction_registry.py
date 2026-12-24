"""Published methods, pinned public sources and native game mappings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Paper:
    title: str
    article: str
    repository: str
    revision: str
    archive_hash: str
    authors_environment: str
    project_games: tuple[str, ...]
    stages: tuple[str, ...]
    full_budget: str

    @property
    def source_url(self):
        return f"https://github.com/{self.repository}/tree/{self.revision}"


PAPERS = {
    "AlphaViT": Paper(
        "AlphaViT: a flexible game-playing AI for multiple games and variable board sizes",
        "https://arxiv.org/html/2408.13871v2",
        "KazuhisaFujita/AlphaViT", "7311ad6918402a0f5e35e279e3a9cc577cc1965e",
        "a347bbe0dacfb39b8eb1289d2cb42fed4129fa500e1a82452ec97ff667631040",
        "Author Connect4.py, Gomoku.py, Othello66.py and Othello_bitboard.py with C rule helpers",
        ("Othello",), ("initial MCTS data", "AlphaViT self-play", "augment and fit", "evaluation"),
        "3,000 iterations, size-specific PUCT searches, augmented queue 100,000 and AdamW",
    ),
    "GNN_Hex": Paper(
        "From Images to Connections: Can DQN with GNNs learn the Strategic Game of Hex?",
        "https://arxiv.org/html/2311.13414",
        "yannikkellerde/GNN_Hex", "f24a9511963aa5a8599c33c089916a01494df158",
        "fc7e6bd5553df68667c53fcf9065444838f3817e7a6a337244eeafa36612ce2f",
        "Hex_game and Shannon graph reductions in graph_game (GraphDQN); C++ hex_graph_game (GraphAra)",
        ("Hex",), ("GraphDQN fit", "long-range and size-transfer evaluation", "GraphAra"),
        "200,000,000 training frames for README GraphDQN arms; see paper §5 for GraphAra",
    ),
    "Searchless_Chess": Paper(
        "Amortized Planning with Large-Scale Transformers: A Case Study on Chess",
        "https://arxiv.org/html/2402.04494",
        "google-deepmind/searchless_chess", "90ae0e6b121673fc3079aaeffa047580bb600c0a",
        "1027f2badd17e9f6b39ac19981cc6c0b7a895ac46b7319ee194c102cac5645c5",
        "python-chess Board for puzzle/tournament states; ChessBench labeled by Stockfish 16",
        ("Chess",), ("ChessBench fit and held-out metrics", "puzzles", "tournament"),
        "10,000,000 Adam updates of 4,096 positions, 128 value bins, 10,000 evaluation puzzles",
    ),
    "Polygames": Paper(
        "Towards a General Transfer Approach for Policy-Value Networks",
        "https://openreview.net/forum?id=vJcTm2u9Ku",
        "facebookarchive/Polygames", "eb5390e57cc38e5287bf6dcfb420308a5995d194", "",
        "C++/JNI game loop with Ludii 1.1.6 .lud rules and LudiiGameWrapper features",
        ("Hex",), ("source/scratch", "channel mapping", "zero-shot/fine-tune", "paired evaluation"),
        "20 hours per task on 8 GPUs, 400 train and 800 evaluation MCTS rollouts, 300 games",
    ),
    "Go_Adversary": Paper(
        "Adversarial Policies Beat Superhuman Go AIs",
        "https://proceedings.mlr.press/v202/wang23g.html",
        "AlignmentResearch/go_attack", "a12008625445fb7a123d0d02cebbd11d6d416fd8",
        "953468abab62ed8ddc81f1e5d2185a3f078563bead219cac46a5ff91ae157536",
        "Author KataGo-custom with 19x19 Tromp–Taylor rules and 6.5 komi",
        ("Go",), ("cp39 victim-play data", "cyclic-s545m vs cp505-v1", "native GTP games"),
        "600 adversary visits and 1,000 games per main evaluation matchup; distributed curriculum for fit",
    ),
    "KLENT": Paper(
        "Revisiting Regularized Policy Optimization for Stable and Efficient Reinforcement Learning in Two-Player Games",
        "https://arxiv.org/abs/2602.10894",
        "KazukiOhta/klent", "b10ff63d3d22422d0eadaa8000261b6b314060b9", "48337486b7fb69821f433094b7eabae5015e188828c50dd1167a25a2696c91da",
        "Pgx 2.5.0 Go 9x9 with the released go_9x9_v0 evaluation opponent",
        ("Go",), ("PGX self-play", "policy and Q fitting", "PGX evaluation", "native Go self-play"),
        "Public trainer defaults to 1,024 x 2,048 rollouts per iteration and 1 billion simulator moves",
    ),
    "GRUSM_ESP": Paper(
        "Reuse of Neural Modules for General Video Game Playing",
        "https://arxiv.org/html/1512.01537",
        "Greuseome/reuse", "785b15b4a484e1e3ad64f433657ee43b5f1f2e54",
        "25adc465efe13f8f1dd121db8a80042ef38756011aaf75b9fa73cf60b38a3051",
        "Atari 2600 ROMs via historical stochastic ALE and a custom FIFO object detector",
        ("Othello",), ("evolve scratch/source", "evolve transfer and random-source controls"),
        "200 generations, 100 evaluations per generation, 5 trials and sticky actions p=.25",
    ),
    "Dragonchess_CMAES": Paper(
        "Evolutionary Transfer Learning for Dragonchess",
        "https://arxiv.org/html/2603.15297v1",
        "joconno2/DragonchessAI", "444777988be6a2597d961f70665b7bd7fa695dd3", "",
        "Historical Python/Numba Dragonchess game.py/moves.py/bitboard.py, three 12x8 layers",
        (), ("Stockfish-heuristic transfer", "CMA-ES", "eight-agent Swiss tournament"),
        "50 Swiss rounds. The paper does not specify the complete CMA-ES budget or seeds.",
    ),
    "Ludii_Hyper_Agents": Paper(
        "General Game Playing Hyper-Agents for Ludii",
        "https://matthewstephenson.info/papers/General%20Game%20Playing%20Hyper-Agents%20for%20Ludii.pdf",
        "thom1135/ludii-hyper-agents", "ca62e10c55e7150186c19612d169802ecc7bdc27",
        "1724e29f8844417d356568e80b96a327ff844d65676ec4220a6f32b377f47cfa",
        "Ludii 1.3.12 Game/Context/Trial and bundled .lud rules, author Java agents and RFC",
        ("Agon", "Bizingo", "Checker", "GameOfY", "Havannah", "Hex", "MiniHexchess", "MuTorere",
         "Othello", "Qubic", "ScoreFour", "Toono", "WatermelonChess"),
        ("ludeme and concept features", "two RF/PMML fits", "author hyper-agent tournament"),
        "150 trees, 50 games per group, one-second move budget and 1,000-move cap in released code",
    ),
}

ATARI = ("Pong", "Breakout", "Asterix", "Bowling", "Freeway", "Boxing", "Space Invaders", "Seaquest")
ALPHA_GAMES = ("Othello", "Othello66", "Gomoku", "Gomoku77", "Gomoku66",
               "Connect4", "Connect4_65", "Connect4_54")
RAINBOW_REVISION = "20f79d12f42912a9ab62b8b9f7ca7b3e8f9bdbe5"
