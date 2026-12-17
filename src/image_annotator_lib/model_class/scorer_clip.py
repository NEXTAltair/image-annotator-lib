"""CLIP ベースの Scorer モデルの実装。

ADR 0002 contract:
- 純 regression scorer (`ImprovedAesthetic` / `WaifuAesthetic`): `["scores"]` のみ、`score_labels=None`。
- canonical label 付き scorer (`PonyV7Aesthetic`): `["scores", "score_labels"]`、
  配布元参照実装の変換式による `score_0` 〜 `score_9` を返す (ADR 0002 補遺)。
"""

from typing import Any, ClassVar, override

from ..core.base import ClipBaseAnnotator
from ..core.types import ScoreScale
from ..core.utils import logger

# --- Improved Aesthetic / Waifu Aesthetic / Pony V7 Aesthetic ---


def pony_score_label(raw: float) -> str:
    """配布元 Colab 参照実装と同一の式で生スコアを score_N ラベルへ変換する。

    Args:
        raw: モデル生出力スコア。

    Returns:
        ``score_0`` 〜 ``score_9`` のラベル文字列。
    """
    bucket = int(max(0.0, min(0.99, raw)) * 10)
    return f"score_{bucket}"


class ImprovedAesthetic(ClipBaseAnnotator):
    """Improved Aesthetic Predictor v2 モデル (1-10 系 regression)。"""

    # ADR 0009: AVA MOS 訓練の非有界 regression。理論値域 1-10、clamp なし。
    SCORE_SCALE: ClassVar[dict[str, ScoreScale]] = {
        "aesthetic": ScoreScale((1.0, 10.0), higher_is_better=True),
    }

    def __init__(self, model_name: str, **kwargs: Any):
        """ImprovedAestheticPredictor を初期化します。"""
        super().__init__(model_name=model_name, **kwargs)
        logger.debug(f"ImprovedAestheticPredictor '{model_name}' initialized.")


class WaifuAesthetic(ClipBaseAnnotator):
    """Waifu Diffusion Aesthetic Predictor v2 モデル (0-1 系 regression)。"""

    # ADR 0009: Sigmoid 出力の有界 regression。値域 0-1。
    SCORE_SCALE: ClassVar[dict[str, ScoreScale]] = {
        "aesthetic": ScoreScale((0.0, 1.0), higher_is_better=True),
    }

    def __init__(self, model_name: str, **kwargs: Any):
        """WaifuAestheticPredictor を初期化します。"""
        super().__init__(model_name=model_name, **kwargs)
        logger.debug(f"WaifuAestheticPredictor '{model_name}' initialized.")


class PonyV7Aesthetic(ClipBaseAnnotator):
    """Pony V7 美的スコア分類器 (purplesmartai/aesthetic-classifier)。

    名目値域 0-1 の生スコア (clamp なし) と、配布元参照実装の
    ``score_0`` 〜 ``score_9`` ラベルを返す。
    """

    # ADR 0009: 参照実装は 0-1 を想定してラベル化で clamp するが、生スコア自体は clamp しない。
    SCORE_SCALE: ClassVar[dict[str, ScoreScale]] = {
        "aesthetic": ScoreScale((0.0, 1.0), higher_is_better=True),
    }

    def __init__(self, model_name: str, **kwargs: Any):
        """PonyV7Aesthetic を初期化します。"""
        super().__init__(model_name=model_name, **kwargs)
        logger.debug(f"PonyV7Aesthetic '{model_name}' initialized.")

    @override
    def _generate_score_labels(self, score: float) -> list[str]:
        """配布元参照実装の変換式で score_N ラベルを返す。"""
        return [pony_score_label(score)]
