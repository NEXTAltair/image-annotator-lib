"""Unit tests for Scorer models.

Tests Pipeline-based scorers (AestheticShadow, CafePredictor) and CLIP-based scorers.

Mock Strategy (Phase C Level 1-2):
- Level 1 (Mock): transformers.pipeline(), CLIP model loading
- Level 2 (Mock): pipeline(images), model.encode_image()
- Level 3 (Real): Score normalization, batch processing, tag generation
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

from image_annotator_lib.core.model_factory import ModelLoad
from image_annotator_lib.core.types import ScoreScale, UnifiedAnnotationResult
from image_annotator_lib.model_class.pipeline_scorers import AestheticShadow, CafePredictor
from image_annotator_lib.model_class.scorer_clip import (
    ImprovedAesthetic,
    PonyV7Aesthetic,
    WaifuAesthetic,
    pony_score_label,
)


def track_loaded_components(mock_load):
    """Facade fakes must publish the state that a real successful loader owns."""

    def load(*args, **kwargs):
        model_name = kwargs["model_name"] if "model_name" in kwargs else args[1]
        device = kwargs["device"] if "device" in kwargs else args[3]
        size_mb = ModelLoad.get_model_size(model_name) or 0.0
        ModelLoad._MODEL_SIZES[model_name] = size_mb
        ModelLoad._update_model_state(model_name, device, "loaded", size_mb)
        return dict(mock_load.return_value)

    mock_load.side_effect = load


@pytest.fixture
def test_image():
    """Create test PIL image."""
    return Image.new("RGB", (224, 224), color="blue")


@pytest.fixture
def test_images_batch():
    """Create batch of test PIL images."""
    return [
        Image.new("RGB", (224, 224), color="red"),
        Image.new("RGB", (256, 256), color="green"),
    ]


@pytest.fixture
def mock_pipeline():
    """Create mock Hugging Face pipeline.

    Mock Strategy:
    - Mock: pipeline creation and execution
    - Real: Output structure (list of dicts with labels and scores)

    Returns:
        Mock pipeline callable
    """
    mock_pipe = MagicMock()

    # Configure pipeline to return classification results
    # AestheticShadow format: [{'label': 'hq', 'score': 0.9}, {'label': 'lq', 'score': 0.1}]
    mock_pipe.return_value = [
        [
            {"label": "hq", "score": 0.85},
            {"label": "lq", "score": 0.15},
        ]
    ]

    return mock_pipe


@pytest.fixture
def mock_cafe_pipeline():
    """Create mock pipeline for CafePredictor.

    Returns:
        Mock pipeline with 'aesthetic' label
    """
    mock_pipe = MagicMock()

    # CafePredictor format: [{'label': 'aesthetic', 'score': 0.67}, {'label': 'not_aesthetic', 'score': 0.33}]
    mock_pipe.return_value = [
        [
            {"label": "aesthetic", "score": 0.67},
            {"label": "not_aesthetic", "score": 0.33},
        ]
    ]

    return mock_pipe


@pytest.fixture
def mock_clip_components():
    """Create mock CLIP model and processor.

    Mock Strategy:
    - Mock: Model and processor creation, encode methods
    - Real: Tensor operations, score calculation

    Returns:
        Dict with mocked CLIP components
    """
    # Mock model
    mock_model = MagicMock()
    mock_model.eval.return_value = mock_model
    mock_model.to.return_value = mock_model

    # Mock image encoder output
    mock_image_features = torch.randn(1, 512)  # CLIP feature dimension
    mock_model.encode_image.return_value = mock_image_features

    # Mock processor
    mock_processor = MagicMock()
    mock_processor_output = {
        "pixel_values": torch.randn(1, 3, 224, 224),
    }
    mock_processor.return_value = mock_processor_output

    # Mock MLP head for aesthetic scoring
    mock_mlp = MagicMock()
    mock_mlp_output = torch.tensor([[0.75]])  # Aesthetic score
    mock_mlp.return_value = mock_mlp_output

    return {
        "model": mock_model,
        "processor": mock_processor,
        "mlp_head": mock_mlp,
        "model_path": "/fake/clip/path",
    }


@pytest.fixture
def mock_aesthetic_shadow_config(managed_config_registry):
    """Register AestheticShadow configuration.

    Mock Strategy:
    - Real: Config registry operations
    - Mock: Model paths (use fake paths)
    """
    config = {
        "class": "AestheticShadow",
        "model_path": "model_name/aesthetic-shadow",
        "device": "cpu",
        "estimated_size_gb": 0.5,
        "type": "scorer",
    }
    managed_config_registry.set("test_aesthetic_shadow", config)
    return "test_aesthetic_shadow"


@pytest.fixture
def mock_cafe_config(managed_config_registry):
    """Register CafePredictor configuration."""
    config = {
        "class": "CafePredictor",
        "model_path": "model_name/cafe_aesthetic",
        "device": "cpu",
        "estimated_size_gb": 0.5,
        "type": "scorer",
    }
    managed_config_registry.set("test_cafe", config)
    return "test_cafe"


@pytest.fixture
def mock_clip_scorer_config(managed_config_registry):
    """Register CLIP scorer configuration.

    Note:
    - base_model is required for CLIP models (validated in __enter__)
    """
    config = {
        "class": "ImprovedAesthetic",
        "model_path": "model_name/improved-aesthetic",
        "device": "cpu",
        "estimated_size_gb": 1.0,
        "type": "scorer",
        "base_model": "ViT-B/32",
    }
    managed_config_registry.set("test_clip_scorer", config)
    return "test_clip_scorer"


@pytest.fixture
def mock_capabilities_canonical_scorer():
    """Mock get_model_capabilities for canonical-label scorer (ADR 0002).

    配布元が canonical label を提供する scorer (aesthetic_shadow_v1/v2, cafe_aesthetic) 用。
    """
    from image_annotator_lib.core.types import TaskCapability

    with patch("image_annotator_lib.core.utils.get_model_capabilities") as mock:
        mock.return_value = {TaskCapability.SCORES, TaskCapability.SCORE_LABELS}
        yield mock


@pytest.fixture
def mock_capabilities_regression_scorer():
    """Mock get_model_capabilities for pure regression scorer (ADR 0002).

    配布元が categorical label を提供しない scorer (ImprovedAesthetic, WaifuAesthetic) 用。
    """
    from image_annotator_lib.core.types import TaskCapability

    with patch("image_annotator_lib.core.utils.get_model_capabilities") as mock:
        mock.return_value = {TaskCapability.SCORES}
        yield mock


@pytest.mark.unit
def test_pipeline_scorer_initialization(
    mock_aesthetic_shadow_config, mock_pipeline, mock_capabilities_canonical_scorer
):
    """Test Pipeline scorer initialization.

    Mock Strategy:
    - Mock: ModelLoad.load_transformers_pipeline_components
    - Real: Config loading, batch_size/task settings, threshold initialization

    Verifies:
    - Pipeline created with correct task and model_path
    - batch_size and task loaded from config
    - SCORE_THRESHOLDS initialized for AestheticShadow
    """
    with patch(
        "image_annotator_lib.core.model_factory.ModelLoad.load_transformers_pipeline_components"
    ) as mock_load:
        track_loaded_components(mock_load)
        mock_load.return_value = {"pipeline": mock_pipeline, "model_path": "/fake/path"}

        scorer = AestheticShadow(mock_aesthetic_shadow_config)

        with scorer:
            # Verify initialization
            assert scorer.model_name == mock_aesthetic_shadow_config
            assert scorer.device == "cpu"
            assert scorer.batch_size == 8  # Default value from PipelineBaseAnnotator
            assert scorer.task == "image-classification"  # Default value
            assert scorer.components is not None
            assert "pipeline" in scorer.components

            # Verify SCORE_THRESHOLDS
            assert scorer.SCORE_THRESHOLDS == {
                "very aesthetic": 0.71,
                "aesthetic": 0.45,
                "displeasing": 0.27,
            }

            # Verify ModelLoad called with correct args
            mock_load.assert_called_once()
            call_args = mock_load.call_args
            assert call_args[0][0] == "image-classification"  # task (default)
            assert call_args[0][2] == "model_name/aesthetic-shadow"  # model_path
            assert call_args[0][3] == "cpu"  # device
            assert call_args[0][4] == 8  # batch_size (default)


@pytest.mark.unit
def test_pipeline_scorer_prediction(
    mock_aesthetic_shadow_config, mock_pipeline, test_image, mock_capabilities_canonical_scorer
):
    """Test Pipeline scorer prediction with mocked pipeline (ADR 0002 contract).

    Mock Strategy:
    - Mock: pipeline(images) returns fake scores
    - Real: Score extraction, formatting, score_labels generation

    Verifies (ADR 0002):
    - pipeline() called with PIL images
    - Scores extracted correctly (hq/lq format)
    - Score values in valid range [0.0, 1.0]
    - score_labels generated by 4-tier threshold (hq=0.85 → "very aesthetic")
    - tags is None (content tag 専用 field)
    """
    with patch(
        "image_annotator_lib.core.model_factory.ModelLoad.load_transformers_pipeline_components"
    ) as mock_load:
        track_loaded_components(mock_load)
        mock_load.return_value = {"pipeline": mock_pipeline, "model_path": "/fake/path"}

        scorer = AestheticShadow(mock_aesthetic_shadow_config)

        with scorer:
            # Process and run inference
            processed = scorer._preprocess_images([test_image])
            raw_outputs = scorer._run_inference(processed)
            formatted = scorer._format_predictions(raw_outputs)

            # Verify pipeline called
            assert mock_pipeline.called
            call_args = mock_pipeline.call_args
            assert len(call_args[0][0]) == 1  # One image

            # Verify output structure
            assert len(formatted) == 1
            assert isinstance(formatted[0], UnifiedAnnotationResult)
            assert "hq" in formatted[0].scores
            assert "lq" in formatted[0].scores

            # Verify score range
            assert 0.0 <= formatted[0].scores["hq"] <= 1.0
            assert 0.0 <= formatted[0].scores["lq"] <= 1.0

            # ADR 0002 invariants: canonical scorer は score_labels を返し tags は None
            assert formatted[0].tags is None
            assert formatted[0].score_labels == ["very aesthetic"]


@pytest.mark.unit
def test_cafe_scorer_prediction(
    mock_cafe_config, mock_cafe_pipeline, test_image, mock_capabilities_canonical_scorer
):
    """Test CafePredictor score extraction + score_labels argmax (ADR 0002 contract).

    Mock Strategy:
    - Mock: pipeline(images) returns 'aesthetic' / 'not_aesthetic' label scores
    - Real: Score extraction logic, argmax label derivation

    Verifies (ADR 0002):
    - scores に aesthetic と not_aesthetic 両方の probability が含まれる (sum=1)
    - score_labels は argmax label の単一要素 ("aesthetic" or "not_aesthetic")
    - tags is None (整数 bin tag は lib では生成しない)
    """
    with patch(
        "image_annotator_lib.core.model_factory.ModelLoad.load_transformers_pipeline_components"
    ) as mock_load:
        track_loaded_components(mock_load)
        mock_load.return_value = {"pipeline": mock_cafe_pipeline, "model_path": "/fake/path"}

        scorer = CafePredictor(mock_cafe_config)

        with scorer:
            # Process and run inference
            processed = scorer._preprocess_images([test_image])
            raw_outputs = scorer._run_inference(processed)
            formatted = scorer._format_predictions(raw_outputs)

            # Verify output
            assert len(formatted) == 1
            assert isinstance(formatted[0], UnifiedAnnotationResult)

            # ADR 0002: 両 label probability を保持 (sum=1)
            assert formatted[0].scores["aesthetic"] == pytest.approx(0.67)
            assert formatted[0].scores["not_aesthetic"] == pytest.approx(0.33)

            # ADR 0002 invariants: canonical scorer は score_labels を返し tags は None
            assert formatted[0].tags is None
            # aesthetic=0.67 > 0.5 → argmax は "aesthetic"
            assert formatted[0].score_labels == ["aesthetic"]


@pytest.mark.unit
def test_clip_scorer_initialization(
    mock_clip_scorer_config, mock_clip_components, mock_capabilities_regression_scorer
):
    """Test CLIP scorer initialization.

    Mock Strategy:
    - Mock: ModelLoad.load_clip_components
    - Real: Config loading, CLIP model selection

    Verifies:
    - CLIP model and processor loaded
    - clip_model config parameter used
    - MLP head for aesthetic scoring initialized
    """
    with patch("image_annotator_lib.core.model_factory.ModelLoad.load_clip_components") as mock_load:
        track_loaded_components(mock_load)
        mock_load.return_value = mock_clip_components

        scorer = ImprovedAesthetic(mock_clip_scorer_config)

        with scorer:
            # Verify initialization
            assert scorer.model_name == mock_clip_scorer_config
            assert scorer.device == "cpu"
            assert scorer.components is not None
            assert "model" in scorer.components
            assert "processor" in scorer.components

            # Verify ModelLoad called
            mock_load.assert_called_once()


@pytest.mark.unit
def test_scorer_batch_processing(
    mock_aesthetic_shadow_config,
    mock_pipeline,
    test_images_batch,
    mock_capabilities_canonical_scorer,
):
    """Test batch processing of multiple images (ADR 0002 contract).

    Mock Strategy:
    - Mock: pipeline(batch) called once
    - Real: Batch loop logic, result aggregation

    Verifies (ADR 0002):
    - All images preprocessed correctly
    - pipeline() called with full batch
    - Results list matches input image count
    - Each result has scores + score_labels (tags is None)
    """
    # Configure mock pipeline for batch
    mock_pipeline.return_value = [
        [{"label": "hq", "score": 0.85}, {"label": "lq", "score": 0.15}],
        [{"label": "hq", "score": 0.60}, {"label": "lq", "score": 0.40}],
    ]

    with patch(
        "image_annotator_lib.core.model_factory.ModelLoad.load_transformers_pipeline_components"
    ) as mock_load:
        track_loaded_components(mock_load)
        mock_load.return_value = {"pipeline": mock_pipeline, "model_path": "/fake/path"}

        scorer = AestheticShadow(mock_aesthetic_shadow_config)

        with scorer:
            # Process batch
            processed = scorer._preprocess_images(test_images_batch)
            raw_outputs = scorer._run_inference(processed)
            formatted = scorer._format_predictions(raw_outputs)

            # Verify batch processing
            assert len(processed) == 2
            assert len(raw_outputs) == 2
            assert len(formatted) == 2

            # Verify pipeline called once with full batch
            assert mock_pipeline.call_count == 1
            call_args = mock_pipeline.call_args
            assert len(call_args[0][0]) == 2  # Two images

            # Verify all results valid + ADR 0002 invariants
            for result in formatted:
                assert isinstance(result, UnifiedAnnotationResult)
                assert "hq" in result.scores
                assert "lq" in result.scores
                assert 0.0 <= result.scores["hq"] <= 1.0
                assert 0.0 <= result.scores["lq"] <= 1.0
                assert result.tags is None
                assert result.score_labels is not None and len(result.score_labels) == 1


# ==============================================================================
# Phase C Week 2: CLIP Scorer Models Tests (2025-12-07)
# ==============================================================================


@pytest.mark.unit
def test_clip_scorer_inference_flow(
    mock_clip_scorer_config, mock_clip_components, test_image, mock_capabilities_regression_scorer
):
    """Test CLIP scorer complete inference flow: encode → normalize → MLP.

    Coverage: Lines 93-119 in core/base/clip.py (_run_inference)

    REAL components:
    - Real tensor normalization (L2 norm)
    - Real tensor shape handling
    - Real score extraction from raw_outputs

    MOCKED:
    - CLIP model.get_image_features()
    - Classifier head (MLP) forward pass

    Scenario:
    1. Preprocess image with CLIP processor
    2. Extract image features via CLIP encoder
    3. Normalize features with L2 norm
    4. Pass through classifier head to get aesthetic score
    5. Format output to UnifiedAnnotationResult

    Assertions:
    - get_image_features called with preprocessed inputs
    - Feature normalization applied correctly
    - Classifier head receives normalized features
    - Raw score extracted and formatted
    - UnifiedAnnotationResult contains score in valid range
    """
    import torch

    with patch("image_annotator_lib.core.model_factory.ModelLoad.load_clip_components") as mock_load:
        track_loaded_components(mock_load)
        # Setup mock CLIP components with realistic tensor flow
        mock_clip_model = MagicMock()
        mock_classifier = MagicMock()

        # Mock image features (512-dim, unnormalized)
        mock_features = torch.randn(1, 512) * 10  # Unnormalized (large magnitude)
        mock_clip_model.get_image_features.return_value = mock_features

        # Mock classifier output (aesthetic score)
        mock_score = torch.tensor([[7.5]])
        mock_classifier.return_value = mock_score

        mock_components = {
            "clip_model": mock_clip_model,
            "model": mock_classifier,
            "processor": mock_clip_components["processor"],
            "model_path": "/fake/clip/path",
        }
        mock_load.return_value = mock_components

        scorer = ImprovedAesthetic(mock_clip_scorer_config)

        with scorer:
            # Preprocess image
            processed = scorer._preprocess_images([test_image])

            # Run inference (REAL normalization logic)
            raw_outputs = scorer._run_inference(processed)

            # Format predictions
            formatted = scorer._format_predictions(raw_outputs)

            # Assert: CLIP encoder called with processed inputs
            mock_clip_model.get_image_features.assert_called_once()
            call_kwargs = mock_clip_model.get_image_features.call_args[1]
            assert "pixel_values" in call_kwargs

            # Assert: Classifier head called (features were normalized)
            mock_classifier.assert_called_once()

            # Assert: Score extracted correctly
            assert raw_outputs.shape == torch.Size([1])  # Batch size 1, squeezed
            assert raw_outputs.item() == 7.5  # Mock score value

            # Assert: UnifiedAnnotationResult formatted correctly
            assert len(formatted) == 1
            result = formatted[0]
            assert result.scores is not None
            assert "aesthetic" in result.scores
            assert result.scores["aesthetic"] == 7.5
            assert result.framework == "pytorch"
            assert result.raw_output is not None
            assert result.raw_output["base_model"] == "ViT-B/32"

            # ADR 0002 invariants: regression scorer は score_labels is None / tags is None
            assert result.tags is None
            assert result.score_labels is None


@pytest.mark.unit
def test_clip_scorer_feature_normalization(
    mock_clip_scorer_config, mock_clip_components, test_image, mock_capabilities_regression_scorer
):
    """Test CLIP feature L2 normalization in inference flow.

    Coverage: Lines 108-112 in core/base/clip.py (feature normalization)

    REAL components:
    - Real L2 normalization computation
    - Real tensor operations (norm, division)

    MOCKED:
    - CLIP model feature extraction
    - Classifier head forward pass

    Scenario:
    1. Mock CLIP returns unnormalized features with large magnitude
    2. _run_inference() applies L2 normalization
    3. Normalized features passed to classifier
    4. Verify normalization: ||features||₂ = 1.0

    Assertions:
    - Features are L2 normalized before classifier
    - Normalized feature magnitude is 1.0
    - Classifier receives normalized inputs
    - No NaN or Inf values after normalization
    """
    import torch

    with patch("image_annotator_lib.core.model_factory.ModelLoad.load_clip_components") as mock_load:
        track_loaded_components(mock_load)
        # Setup mock with unnormalized features
        mock_clip_model = MagicMock()
        mock_classifier = MagicMock()

        # Create unnormalized features (large magnitude)
        unnormalized_features = torch.randn(1, 512) * 100  # Scale by 100
        mock_clip_model.get_image_features.return_value = unnormalized_features

        # Mock classifier to return normalized features for inspection
        def classifier_side_effect(features):
            # Store normalized features for verification
            classifier_side_effect.normalized_features = features.clone()
            return torch.tensor([[6.5]])

        mock_classifier.side_effect = classifier_side_effect

        mock_components = {
            "clip_model": mock_clip_model,
            "model": mock_classifier,
            "processor": mock_clip_components["processor"],
            "model_path": "/fake/clip/path",
        }
        mock_load.return_value = mock_components

        scorer = ImprovedAesthetic(mock_clip_scorer_config)

        with scorer:
            # Preprocess and run inference
            processed = scorer._preprocess_images([test_image])
            raw_outputs = scorer._run_inference(processed)

            # Verify classifier was called
            assert mock_classifier.called

            # Verify normalization was applied
            normalized_features = classifier_side_effect.normalized_features

            # Check L2 norm is 1.0 (within floating point tolerance)
            feature_norm = torch.norm(normalized_features, p=2, dim=-1)
            assert torch.allclose(feature_norm, torch.tensor([1.0]), atol=1e-6), (
                f"Feature norm should be 1.0, got {feature_norm.item()}"
            )

            # Verify no NaN or Inf values
            assert not torch.isnan(normalized_features).any(), "Normalized features contain NaN"
            assert not torch.isinf(normalized_features).any(), "Normalized features contain Inf"

            # Verify output is valid
            assert raw_outputs.shape == torch.Size([1])
            assert not torch.isnan(raw_outputs).any()
            assert not torch.isinf(raw_outputs).any()


@pytest.mark.unit
def test_clip_scorer_handles_transformers5_pooled_output(
    mock_clip_scorer_config, mock_clip_components, test_image, mock_capabilities_regression_scorer
):
    """Issue #139 (A-1) regression: transformers 5.x の get_image_features 戻り値型に追従する。

    transformers 5.x で CLIPModel.get_image_features は tensor ではなく
    BaseModelOutputWithPooling を返し、射影済み image embeds は .pooler_output に入る。
    旧実装は戻り値を直接 .norm() していたため AttributeError で落ちていた。
    本テストは get_image_features が pooler_output 付きオブジェクトを返しても
    _run_inference が pooler_output を取り出して正常にスコアを計算することを固定する。
    """
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    with patch("image_annotator_lib.core.model_factory.ModelLoad.load_clip_components") as mock_load:
        track_loaded_components(mock_load)
        mock_clip_model = MagicMock()
        mock_classifier = MagicMock()

        # transformers 5.x の戻り値を忠実に再現 (.pooler_output に射影済み embeds、.norm は無い)
        pooled = torch.randn(1, 512) * 10
        mock_clip_model.get_image_features.return_value = BaseModelOutputWithPooling(pooler_output=pooled)
        mock_classifier.return_value = torch.tensor([[7.5]])

        mock_components = {
            "clip_model": mock_clip_model,
            "model": mock_classifier,
            "processor": mock_clip_components["processor"],
            "model_path": "/fake/clip/path",
        }
        mock_load.return_value = mock_components

        scorer = ImprovedAesthetic(mock_clip_scorer_config)

        with scorer:
            processed = scorer._preprocess_images([test_image])
            raw_outputs = scorer._run_inference(processed)

            # pooler_output が取り出され classifier に渡り、スコアが計算されること
            mock_classifier.assert_called_once()
            normalized = mock_classifier.call_args[0][0]
            assert torch.allclose(torch.norm(normalized, p=2, dim=-1), torch.tensor([1.0]), atol=1e-6)
            assert raw_outputs.shape == torch.Size([1])
            assert raw_outputs.item() == 7.5


# ==============================================================================
# Issue #142 回帰テスト: WaifuAesthetic fc{n} キー対応
# ==============================================================================


@pytest.mark.unit
def test_infer_classifier_structure_fc_pattern():
    """Issue #142 回帰: fc{n}.weight パターンから隠れ層サイズを正しく推測する。

    WaifuAesthetic の重みファイルは fc1/fc2/fc3 命名を使用するため、
    layers.{n} パターン検索が失敗してデフォルト [1024, 128, 64, 16] が使用されていた。
    fc パターンへのフォールバックで [256, 128] が返ることを確認する。
    """
    import torch

    from image_annotator_lib.core.loaders.clip_loader import CLIPLoader

    loader = CLIPLoader("WaifuAesthetic", "cpu")
    state_dict = {
        "fc1.weight": torch.zeros(256, 512),
        "fc1.bias": torch.zeros(256),
        "fc2.weight": torch.zeros(128, 256),
        "fc2.bias": torch.zeros(128),
        "fc3.weight": torch.zeros(1, 128),
        "fc3.bias": torch.zeros(1),
    }
    hidden_sizes = loader._infer_classifier_structure(state_dict)
    assert hidden_sizes == [256, 128]


@pytest.mark.unit
def test_remap_state_dict_fc_keys():
    """Issue #142 回帰: fc{n} キーが classifier の layers.{n} キーに正しくリネームされる。

    リネーム後、fc プレフィックスのキーが消え、layers プレフィックスのキーが生成され、
    テンソルの内容は元の値と同一であることを確認する。
    """
    import torch
    import torch.nn as nn

    from image_annotator_lib.core.classifier import Classifier
    from image_annotator_lib.core.loaders.clip_loader import CLIPLoader

    loader = CLIPLoader("WaifuAesthetic", "cpu")
    original_fc1_weight = torch.zeros(256, 512)
    fc_state_dict = {
        "fc1.weight": original_fc1_weight,
        "fc1.bias": torch.zeros(256),
        "fc2.weight": torch.zeros(128, 256),
        "fc2.bias": torch.zeros(128),
        "fc3.weight": torch.zeros(1, 128),
        "fc3.bias": torch.zeros(1),
    }
    classifier = Classifier(
        512,
        [256, 128],
        1,
        use_activation=True,
        activation=nn.ReLU,
        use_final_activation=True,
        final_activation=nn.Sigmoid,
    )
    remapped = loader._remap_state_dict_keys(fc_state_dict, classifier)

    assert "layers.0.weight" in remapped
    assert "layers.0.bias" in remapped
    assert not any(k.startswith("fc") for k in remapped)
    assert torch.equal(remapped["layers.0.weight"], original_fc1_weight)


@pytest.mark.unit
def test_waifuaesthetic_classifier_loads_fc_weights():
    """Issue #142 回帰: fc 形式の重みが classifier に正しくロードされる（ランダム初期化ではない）。

    修正前は load_state_dict(strict=False) でキー不一致により全重みが無視され、
    ランダム初期化のまま固定値 0.5565 を返していた。
    修正後は fc{n} → layers.{n} のリネームが行われ、元の重みが反映されることを確認する。
    """
    import torch

    from image_annotator_lib.core.loaders.clip_loader import CLIPLoader

    loader = CLIPLoader("WaifuAesthetic", "cpu")
    expected_weight = torch.randn(256, 512)
    fc_state_dict = {
        "fc1.weight": expected_weight.clone(),
        "fc1.bias": torch.randn(256),
        "fc2.weight": torch.randn(128, 256),
        "fc2.bias": torch.randn(128),
        "fc3.weight": torch.randn(1, 128),
        "fc3.bias": torch.randn(1),
    }
    classifier_head = loader._create_and_load_classifier_head(
        input_size=512,
        hidden_sizes=[256, 128],
        state_dict=fc_state_dict,
        activation_type="ReLU",
        final_activation_type="Sigmoid",
        model_path_for_log="test/aes-B32-v0.pth",
    )
    loaded_state = classifier_head.state_dict()
    assert torch.equal(loaded_state["layers.0.weight"], expected_weight)


# ==============================================================================
# Issue #197 (Task L1): CLIPLoader Lightning checkpoint & missing keys 検出
# ==============================================================================


@pytest.mark.unit
def test_normalize_checkpoint_unwraps_lightning_and_renames_model_prefix():
    """Lightning checkpoint から state_dict を展開し model.N.* を layers.N.* へ読み替える。"""
    from image_annotator_lib.core.loaders.clip_loader import CLIPLoader

    loader = CLIPLoader("pony_v7_aesthetic", "cpu")
    w0 = torch.randn(1024, 768)
    ckpt = {
        "epoch": 3,
        "pytorch-lightning_version": "2.3.3",
        "state_dict": {
            "model.0.weight": w0,
            "model.0.bias": torch.zeros(1024),
            "model.3.weight": torch.zeros(512, 1024),
            "model.3.bias": torch.zeros(512),
            "model.6.weight": torch.zeros(1, 512),
            "model.6.bias": torch.zeros(1),
        },
    }
    sd = loader._normalize_checkpoint(ckpt)
    assert set(sd) == {f"layers.{i}.{p}" for i in (0, 3, 6) for p in ("weight", "bias")}
    assert torch.equal(sd["layers.0.weight"], w0)
    assert loader._infer_classifier_structure(sd) == [1024, 512]


@pytest.mark.unit
def test_normalize_checkpoint_passes_flat_state_dict_through():
    """平坦な state_dict は変更せずそのまま返す。"""
    from image_annotator_lib.core.loaders.clip_loader import CLIPLoader

    loader = CLIPLoader("ImprovedAesthetic", "cpu")
    flat = {"layers.0.weight": torch.zeros(2, 2)}
    assert loader._normalize_checkpoint(flat) is flat


@pytest.mark.unit
def test_pony_head_loads_all_weights_with_relu():
    """正規化後の state_dict が Classifier([1024, 512], ReLU) に欠落なくロードされる。"""
    from image_annotator_lib.core.loaders.clip_loader import CLIPLoader

    loader = CLIPLoader("pony_v7_aesthetic", "cpu")
    w6 = torch.randn(1, 512)
    ckpt = {
        "epoch": 3,
        "pytorch-lightning_version": "2.3.3",
        "state_dict": {
            "model.0.weight": torch.randn(1024, 768),
            "model.0.bias": torch.randn(1024),
            "model.3.weight": torch.randn(512, 1024),
            "model.3.bias": torch.randn(512),
            "model.6.weight": w6.clone(),
            "model.6.bias": torch.randn(1),
        },
    }
    sd = loader._normalize_checkpoint(ckpt)
    head = loader._create_and_load_classifier_head(
        input_size=768,
        hidden_sizes=[1024, 512],
        state_dict=sd,
        activation_type="ReLU",
        final_activation_type=None,
        model_path_for_log="test/v2.ckpt",
    )
    assert torch.equal(head.state_dict()["layers.6.weight"], w6)


@pytest.mark.unit
def test_classifier_head_missing_keys_raises_model_load_error():
    """分類器ヘッドに読み込まれないキーがあれば ModelLoadError を送出する。"""
    from image_annotator_lib.core.loaders.clip_loader import CLIPLoader
    from image_annotator_lib.exceptions.errors import ModelLoadError

    loader = CLIPLoader("pony_v7_aesthetic", "cpu")
    partial_sd = {
        "layers.0.weight": torch.randn(1024, 768),
        "layers.0.bias": torch.randn(1024),
    }
    with pytest.raises(ModelLoadError):
        loader._create_and_load_classifier_head(
            input_size=768,
            hidden_sizes=[1024, 512],
            state_dict=partial_sd,
            activation_type="ReLU",
            final_activation_type=None,
            model_path_for_log="test/partial.ckpt",
        )


@pytest.mark.unit
def test_improved_aesthetic_layout_passes_missing_keys_check():
    """ImprovedAesthetic の実キー構成 (layers.{0,2,4,6,7}, activation なし) でロードが通る。"""
    from image_annotator_lib.core.loaders.clip_loader import CLIPLoader

    loader = CLIPLoader("ImprovedAesthetic", "cpu")
    w7 = torch.randn(1, 16)
    sd = {
        "layers.0.weight": torch.randn(1024, 768),
        "layers.0.bias": torch.randn(1024),
        "layers.2.weight": torch.randn(128, 1024),
        "layers.2.bias": torch.randn(128),
        "layers.4.weight": torch.randn(64, 128),
        "layers.4.bias": torch.randn(64),
        "layers.6.weight": torch.randn(16, 64),
        "layers.6.bias": torch.randn(16),
        "layers.7.weight": w7.clone(),
        "layers.7.bias": torch.randn(1),
    }
    hidden_sizes = loader._infer_classifier_structure(sd)
    assert hidden_sizes == [1024, 128, 64, 16]
    head = loader._create_and_load_classifier_head(
        input_size=768,
        hidden_sizes=hidden_sizes,
        state_dict=sd,
        activation_type=None,
        final_activation_type=None,
        model_path_for_log="test/sac+logos+ava1-l14-linearMSE.pth",
    )
    assert torch.equal(head.state_dict()["layers.7.weight"], w7)


# ==============================================================================
# Issue #144: score_scales メタデータ (ADR 0009)
# ==============================================================================


@pytest.mark.unit
def test_aesthetic_shadow_format_predictions_score_scales(
    mock_aesthetic_shadow_config, mock_pipeline, mock_capabilities_canonical_scorer
):
    """ADR 0009: AestheticShadow が hq/lq の値域メタデータを返す。

    hq は higher_is_better=True、lq は値が小さいほど良いため False。
    """
    with patch(
        "image_annotator_lib.core.model_factory.ModelLoad.load_transformers_pipeline_components"
    ) as mock_load:
        track_loaded_components(mock_load)
        mock_load.return_value = {"pipeline": mock_pipeline, "model_path": "/fake/path"}

        scorer = AestheticShadow(mock_aesthetic_shadow_config)
        with scorer:
            raw_outputs = [[{"label": "hq", "score": 0.85}, {"label": "lq", "score": 0.15}]]
            formatted = scorer._format_predictions(raw_outputs)

        scales = formatted[0].score_scales
        assert scales == {
            "hq": ScoreScale((0.0, 1.0), higher_is_better=True),
            "lq": ScoreScale((0.0, 1.0), higher_is_better=False),
        }
        assert scales["hq"].range == (0.0, 1.0)
        assert scales["hq"].higher_is_better is True
        assert scales["lq"].higher_is_better is False


@pytest.mark.unit
def test_cafe_format_predictions_score_scales(
    mock_cafe_config, mock_cafe_pipeline, mock_capabilities_canonical_scorer
):
    """ADR 0009: CafePredictor が aesthetic/not_aesthetic の値域メタデータを返す。"""
    with patch(
        "image_annotator_lib.core.model_factory.ModelLoad.load_transformers_pipeline_components"
    ) as mock_load:
        track_loaded_components(mock_load)
        mock_load.return_value = {"pipeline": mock_cafe_pipeline, "model_path": "/fake/path"}

        scorer = CafePredictor(mock_cafe_config)
        with scorer:
            raw_outputs = [
                [{"label": "aesthetic", "score": 0.67}, {"label": "not_aesthetic", "score": 0.33}]
            ]
            formatted = scorer._format_predictions(raw_outputs)

        scales = formatted[0].score_scales
        assert scales == {
            "aesthetic": ScoreScale((0.0, 1.0), higher_is_better=True),
            "not_aesthetic": ScoreScale((0.0, 1.0), higher_is_better=False),
        }


@pytest.mark.unit
def test_improved_aesthetic_format_predictions_score_scales(
    mock_clip_scorer_config, mock_clip_components, test_image, mock_capabilities_regression_scorer
):
    """ADR 0009: ImprovedAesthetic は非有界 regression (1-10) の値域を返す。"""
    import torch

    with patch("image_annotator_lib.core.model_factory.ModelLoad.load_clip_components") as mock_load:
        track_loaded_components(mock_load)
        mock_clip_model = MagicMock()
        mock_classifier = MagicMock()
        mock_clip_model.get_image_features.return_value = torch.randn(1, 512) * 10
        mock_classifier.return_value = torch.tensor([[7.5]])
        mock_load.return_value = {
            "clip_model": mock_clip_model,
            "model": mock_classifier,
            "processor": mock_clip_components["processor"],
            "model_path": "/fake/clip/path",
        }

        scorer = ImprovedAesthetic(mock_clip_scorer_config)
        with scorer:
            processed = scorer._preprocess_images([test_image])
            raw_outputs = scorer._run_inference(processed)
            formatted = scorer._format_predictions(raw_outputs)

        scales = formatted[0].score_scales
        assert scales == {"aesthetic": ScoreScale((1.0, 10.0), higher_is_better=True)}
        assert scales["aesthetic"].range == (1.0, 10.0)


@pytest.mark.unit
def test_waifu_aesthetic_score_scale_class_attr():
    """ADR 0009: WaifuAesthetic は有界 regression (0-1) の値域を宣言する。

    クラス属性 SCORE_SCALE を直接検証する (重みロードを伴わない軽量検証)。
    """
    assert WaifuAesthetic.SCORE_SCALE == {"aesthetic": ScoreScale((0.0, 1.0), higher_is_better=True)}
    # 値域が衝突 key でも Improved と異なることを固定 (ADR 0009 の懸念点)
    assert ImprovedAesthetic.SCORE_SCALE["aesthetic"].range == (1.0, 10.0)
    assert WaifuAesthetic.SCORE_SCALE["aesthetic"].range == (0.0, 1.0)


@pytest.mark.unit
def test_score_scale_is_frozen():
    """ScoreScale は frozen dataclass で不変であること。"""
    import dataclasses

    scale = ScoreScale((0.0, 1.0))
    assert scale.higher_is_better is True  # default
    with pytest.raises(dataclasses.FrozenInstanceError):
        scale.higher_is_better = False


# ==============================================================================
# Issue #197 (Task L2): PonyV7Aesthetic & score_labels フック
# ==============================================================================


@pytest.fixture
def mock_pony_scorer_config(managed_config_registry):
    """Register PonyV7Aesthetic configuration."""
    config = {
        "class": "PonyV7Aesthetic",
        "model_path": "model_name/pony-v7-aesthetic",
        "base_model": "openai/clip-vit-large-patch14",
        "device": "cpu",
        "activation_type": "ReLU",
        "estimated_size_gb": 0.016,
        "type": "scorer",
        "capabilities": ["scores", "score_labels"],
    }
    managed_config_registry.set("test_pony_v7_aesthetic", config)
    return "test_pony_v7_aesthetic"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw", "label"),
    [
        (-0.5, "score_0"),
        (0.0, "score_0"),
        (0.0999, "score_0"),
        (0.1, "score_1"),
        (0.5, "score_5"),
        (0.7, "score_7"),
        (0.99, "score_9"),
        (1.0, "score_9"),
        (3.2, "score_9"),
    ],
)
def test_pony_score_label_matches_reference(raw, label):
    """配布元参照実装のラベル変換式の境界値が一致する。"""
    assert pony_score_label(raw) == label


@pytest.mark.unit
def test_pony_format_predictions_returns_raw_score_and_label(
    mock_pony_scorer_config, mock_clip_components, test_image, mock_capabilities_canonical_scorer
):
    """PonyV7Aesthetic が生スコア (clamp なし) と score_N ラベルを返す。"""
    with patch("image_annotator_lib.core.model_factory.ModelLoad.load_clip_components") as mock_load:
        track_loaded_components(mock_load)
        mock_clip_model = MagicMock()
        mock_classifier = MagicMock()
        mock_clip_model.get_image_features.return_value = torch.randn(1, 768) * 10
        mock_classifier.return_value = torch.tensor([[0.734]])
        mock_load.return_value = {
            "clip_model": mock_clip_model,
            "model": mock_classifier,
            "processor": mock_clip_components["processor"],
            "model_path": "/fake/v2.ckpt",
        }

        scorer = PonyV7Aesthetic(mock_pony_scorer_config)
        with scorer:
            processed = scorer._preprocess_images([test_image])
            raw_outputs = scorer._run_inference(processed)
            formatted = scorer._format_predictions(raw_outputs)

        assert len(formatted) == 1
        result = formatted[0]
        assert result.scores == {"aesthetic": pytest.approx(0.734)}
        assert result.score_labels == ["score_7"]
        assert result.score_scales == {"aesthetic": ScoreScale((0.0, 1.0), higher_is_better=True)}
        assert result.tags is None

        # 数値スコア自体は clamp しない (ADR 0009)
        unclamped = scorer._format_predictions(torch.tensor([1.25]))
        assert unclamped[0].scores == {"aesthetic": pytest.approx(1.25)}
        assert unclamped[0].score_labels == ["score_9"]


@pytest.mark.unit
def test_improved_aesthetic_still_returns_no_score_labels(
    mock_clip_scorer_config, mock_clip_components, test_image, mock_capabilities_regression_scorer
):
    """既存 regression scorer (ImprovedAesthetic) は score_labels が None のまま。"""
    with patch("image_annotator_lib.core.model_factory.ModelLoad.load_clip_components") as mock_load:
        track_loaded_components(mock_load)
        mock_clip_model = MagicMock()
        mock_classifier = MagicMock()
        mock_clip_model.get_image_features.return_value = torch.randn(1, 512) * 10
        mock_classifier.return_value = torch.tensor([[6.2]])
        mock_load.return_value = {
            "clip_model": mock_clip_model,
            "model": mock_classifier,
            "processor": mock_clip_components["processor"],
            "model_path": "/fake/clip/path",
        }

        scorer = ImprovedAesthetic(mock_clip_scorer_config)
        with scorer:
            processed = scorer._preprocess_images([test_image])
            raw_outputs = scorer._run_inference(processed)
            formatted = scorer._format_predictions(raw_outputs)

        assert formatted[0].scores == {"aesthetic": pytest.approx(6.2)}
        assert formatted[0].score_labels is None
        assert formatted[0].tags is None
