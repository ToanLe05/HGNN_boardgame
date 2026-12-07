"""Cấu hình cho một phiên huấn luyện; có thể ghi đè đường dẫn trên Windows."""
from dataclasses import dataclass
from pathlib import Path
import os
import shutil
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHESS_ROOT = Path(__file__).resolve().parent
LOCAL_STOCKFISH = (
    CHESS_ROOT
    / "tools"
    / "stockfish"
    / "stockfish"
    / "stockfish-windows-x86-64-universal.exe"
)
LOCAL_LUDII_JAR = PROJECT_ROOT / "LudiiPythonAI" / "Ludii.jar"


@dataclass
class TrainingConfig:
    stockfish_path: str = os.environ.get(
        "STOCKFISH_PATH",
        str(LOCAL_STOCKFISH if LOCAL_STOCKFISH.is_file()
            else shutil.which("stockfish") or "/usr/games/stockfish"),
    )
    ludii_jar: str = str(LOCAL_LUDII_JAR)
    stockfish_depth: int = 10
    temperature: float = 1.0
    max_plies: int = 1000
    learning_rate: float = 1e-4
    checkpoint_interval: int = 10
    checkpoint_dir: str = str(CHESS_ROOT / "checkpoints")
    hidden_dim: int = 128
    hgnn_depth: int = 2
    num_evolved_hyperedges: int = 8
    policy_hidden_dims: tuple | None = None
    value_hidden_dims: tuple = ()
    dnn_activation: str = "relu"
    hgnn_normalization: str = "symmetric"
    node_pooling: str = "masked"
    sac_critic_warmup: int = 32
    sac_min_actor_updates: int = 32
    evolution_diagnostics: bool = True
    evolution_top_k: int = 10
    fitness_alpha: float = 0.5
    fitness_self_play_games: int = 100
    subpopulation_size: int = 10
    collaboration_trials: int = 2
    evolution_mutation_rate: float = 0.1
    evolution_mutation_std: float = 0.01
    evolution_burst_patience: int = 5
    claim_min_probability: float = 0.8
    claim_max_value: float = 0.5
    longest_game_plies: int = 0
    length_config_path: str = str(CHESS_ROOT / "training_config.json")

    def __post_init__(self):
        from hgnn_boardgame.configuration import validate_behavior
        validate_behavior(self)
        population_size = self.subpopulation_size * self.collaboration_trials
        if (self.subpopulation_size < 2 or self.collaboration_trials < 2 or
                population_size % 2 or not 1 <= self.evolution_top_k <= population_size):
            raise ValueError('Invalid subpopulation/trials/top-k settings; assembled population must be even')
        if (not 0 <= self.fitness_alpha <= 1 or self.fitness_self_play_games % 2 or
                self.fitness_self_play_games < 2 * (population_size - 1)):
            raise ValueError('Fitness needs alpha in [0,1] and enough even games to meet every opponent in both colors')
        if (not 0 < self.evolution_mutation_rate <= 1 or
                not 0 < self.evolution_mutation_std < float('inf') or self.evolution_burst_patience < 1):
            raise ValueError('Invalid mutation or burst settings')
        if self.hidden_dim < 1 or self.hgnn_depth < 2 or self.num_evolved_hyperedges < 1:
            raise ValueError("Invalid HGNN dimensions (depth must be >= 2)")
        if self.policy_hidden_dims is None:
            self.policy_hidden_dims = (self.hidden_dim,)
        self.policy_hidden_dims = tuple(self.policy_hidden_dims)
        self.value_hidden_dims = tuple(self.value_hidden_dims)
        if not self.policy_hidden_dims or any(type(x) is not int or x < 1
                for x in self.policy_hidden_dims + self.value_hidden_dims):
            raise ValueError("DNN hidden widths must be positive integers")
        if self.dnn_activation not in ('relu', 'tanh', 'gelu'):
            raise ValueError("Unsupported DNN activation")
        path = Path(self.length_config_path)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.longest_game_plies = max(self.longest_game_plies, saved.get("longest_game_plies", 0))
            self.max_plies = max(self.max_plies, saved.get("max_plies", 0), self.longest_game_plies)
        if not 0 <= self.claim_min_probability <= 1 or not -1 <= self.claim_max_value <= 1:
            raise ValueError("Invalid claim thresholds")
        if self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be positive")

    def record_game_length(self, plies):
        """Persist a monotone observed record; this is not a training cutoff."""
        if plies < 0:
            raise ValueError("plies must be nonnegative")
        path = Path(self.length_config_path)
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.longest_game_plies = max(plies, self.longest_game_plies, saved.get("longest_game_plies", 0))
        self.max_plies = max(self.max_plies, self.longest_game_plies, saved.get("max_plies", 0))
        payload = dict(max_plies=self.max_plies, longest_game_plies=self.longest_game_plies,
                       training_ply_cutoff=False, unit="half-moves / plies")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)

    @property
    def checkpoint_path(self):
        return Path(self.checkpoint_dir) / "hgnn_chess_latest.pt"

    def network_config(self):
        return dict(hidden_dim=self.hidden_dim, hgnn_depth=self.hgnn_depth,
                    num_evolved_hyperedges=self.num_evolved_hyperedges,
                    policy_hidden_dims=list(self.policy_hidden_dims),
                    value_hidden_dims=list(self.value_hidden_dims),
                    dnn_activation=self.dnn_activation,
                    hgnn_normalization=self.hgnn_normalization, node_pooling=self.node_pooling)
