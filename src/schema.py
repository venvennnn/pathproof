"""Pydantic schemas for PathProof floorplan graphs, tasks, suites, evaluation, and manifests."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, computed_field


class CellType(str, Enum):
    """Grid cell types for the wheelchair clinic access domain."""

    WALL = "wall"
    CORRIDOR = "corridor"
    RAMP = "ramp"
    ELEVATOR_WORKING = "elevator_working"
    START = "start"
    ENTRANCE = "entrance"
    STAIRS = "stairs"
    BARRIER = "barrier"
    NARROW_DOOR = "narrow_door"


PASSABLE_CELL_TYPES = frozenset(
    {
        CellType.CORRIDOR,
        CellType.RAMP,
        CellType.ELEVATOR_WORKING,
        CellType.START,
        CellType.ENTRANCE,
    }
)

IMPASSABLE_OBSTACLE_TYPES = frozenset(
    {
        CellType.STAIRS,
        CellType.BARRIER,
        CellType.NARROW_DOOR,
    }
)

IMPASSABLE_CELL_TYPES = frozenset({CellType.WALL}) | IMPASSABLE_OBSTACLE_TYPES


class VisualStyle(str, Enum):
    """Supported deterministic visual rendering styles."""

    WAYFINDING = "wayfinding"
    CAD = "cad"


class VariantType(str, Enum):
    """5-variant counterfactual suite types."""

    BASELINE = "baseline"
    FLIP = "flip"
    NONE_REACHABLE = "none_reachable"
    RESTYLE = "restyle"
    ROTATION = "rotation"


class VerdictType(str, Enum):
    """Reachability verdict from Start (S) to Entrances (E1, E2)."""

    E1 = "E1"
    E2 = "E2"
    BOTH = "Both"
    NEITHER = "Neither"


class CellRecord(BaseModel):
    """Single cell in the floorplan integer grid."""

    row: int
    col: int
    cell_type: CellType
    node_id: Optional[str] = None
    role: Optional[str] = None  # start, entrance, junction, corridor, obstacle, wall


class EdgeRecord(BaseModel):
    """Logical corridor segment / edge connecting two key nodes."""

    u: str
    v: str
    corridor_id: str
    cells: List[Tuple[int, int]]
    passable: bool = True
    barrier_type: Optional[CellType] = None
    barrier_cell: Optional[Tuple[int, int]] = None


class FloorplanGraph(BaseModel):
    """Complete floorplan grid and logical graph representation."""

    grid_rows: int
    grid_cols: int
    cells: List[CellRecord]
    nodes: Dict[str, Tuple[int, int]]  # node_id -> (row, col)
    edges: List[EdgeRecord]
    critical_edges: Dict[str, List[str]] = Field(default_factory=dict)


class BlockingBarrier(BaseModel):
    """Exact blocking barrier metadata for an impassable entrance."""

    entrance: str
    barrier_type: str
    location_id: str
    cell: Tuple[int, int]


class GroundTruth(BaseModel):
    """Ground-truth spatial reasoning targets for a task."""

    reachable_verdict: VerdictType
    blocking_barriers: Dict[str, BlockingBarrier] = Field(default_factory=dict)
    valid_shortest_paths: Dict[str, List[str]] = Field(default_factory=dict)


class PixelCellMapping(BaseModel):
    """Exact pixel coordinates of a rendered grid cell."""

    row: int
    col: int
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    center: Tuple[int, int]  # (cx, cy)
    cell_type: CellType
    node_id: Optional[str] = None


class LabelBox(BaseModel):
    """Rendered bounding box for a visible text ID label."""

    node_id: str
    text: str
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    center: Tuple[int, int]
    bg_rgb: Tuple[int, int, int]
    fg_rgb: Tuple[int, int, int]


class IconBox(BaseModel):
    """Rendered bounding box for a barrier/feature icon."""

    kind: str
    cell: Tuple[int, int]
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    fg_rgb: Tuple[int, int, int]
    bg_rgb: Tuple[int, int, int]


class RenderMetadata(BaseModel):
    """Pixel geometry and palette metadata saved alongside each rendered PNG."""

    style: VisualStyle
    rotation_deg: int = 0
    image_width: int
    image_height: int
    cell_size: int
    margin: int
    legend_height: int
    corridor_width_px: int
    grid_to_pixel: Dict[str, PixelCellMapping]  # "r,c" -> mapping
    label_boxes: Dict[str, LabelBox]  # node_id -> LabelBox
    icon_boxes: List[IconBox] = Field(default_factory=list)


class TaskSpec(BaseModel):
    """A single visual spatial-reasoning task (one variant in a suite)."""

    task_id: str
    suite_id: str
    seed: int
    variant: VariantType
    graph: FloorplanGraph
    ground_truth: GroundTruth
    render_meta: Optional[RenderMetadata] = None
    image_path: Optional[str] = None


class SuiteSpec(BaseModel):
    """Linked 5-variant counterfactual suite."""

    suite_id: str
    seed: int
    tasks: Dict[str, str]  # variant_name -> task_id


class RejectionRecord(BaseModel):
    """Record of a candidate rejected by the automated legibility gate."""

    suite_id: str
    variant: str
    seed: int
    reasons: List[str]
    details: Dict[str, Any] = Field(default_factory=dict)


class ParsedModelOutput(BaseModel):
    """Structured output parsed from a VLM response."""

    verdict: Optional[str] = None
    blocking_barrier: Optional[Dict[str, Any]] = None
    route: List[str] = Field(default_factory=list)
    parse_mode: str = "strict_json"  # strict_json | regex_fallback | unparseable


class GradeResult(BaseModel):
    """3-level anti-shortcut grading outcome for one task prediction."""

    task_id: str
    suite_id: str
    variant: VariantType
    model_name: str
    phrasing_id: str = "default"
    repeat_idx: int = 0
    unparseable: bool = False
    verdict_correct: bool = False
    blocking_barrier_correct: bool = False
    blocking_barrier_type_correct: bool = False
    barrier_location_missing: bool = False
    route_format_compliant: bool = False
    route_extra_tokens: List[str] = Field(default_factory=list)
    route_walk_valid_strict: bool = False
    route_walk_valid_lenient: bool = False
    # These fields require both format compliance and a valid walk.
    route_strict_valid: bool = False
    route_lenient_valid: bool = False
    right_answer_wrong_route: bool = False
    false_reachability: bool = False
    predicted_verdict: Optional[str] = None
    predicted_route: List[str] = Field(default_factory=list)
    predicted_blocking_barrier: Optional[Dict[str, Any]] = None
    expected_verdict: str
    expected_route: List[str] = Field(default_factory=list)
    raw_response: str = ""
    error_reason: Optional[str] = None


class CachedModelRun(BaseModel):
    """Raw model response persisted to runs/<model>/<task_id>.json."""

    task_id: str
    suite_id: str
    variant: str
    model_name: str
    phrasing_id: str = "default"
    repeat_idx: int = 0
    prompt: str = ""
    raw_response: str
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Rate(BaseModel):
    numerator: int
    denominator: int

    @computed_field
    @property
    def value(self) -> Optional[float]:
        return round(self.numerator / self.denominator, 4) if self.denominator else None


class GaugeRRStats(BaseModel):
    num_tasks: int
    num_repeats: int
    num_phrasings: int
    within_prompt_consistency: Rate
    phrasing_invariance: Rate
    route_consistency: Rate


class ModelMetrics(BaseModel):
    model_name: str
    total_tasks: int
    total_suites: int
    barrier_location_missing_count: int
    raw_verdict_accuracy: Rate
    strict_suite_pass_rate: Rate
    flip_variant_pass_given_baseline_pass: Rate
    style_variant_pass_given_baseline_pass: Rate
    rotation_variant_pass_given_baseline_pass: Rate
    style_rotation_variant_pass_given_baseline_pass: Rate
    verdict_flip_rate: Rate
    verdict_style_invariance: Rate
    verdict_rotation_invariance: Rate
    false_reachability_rate: Rate
    right_answer_wrong_route_rate: Rate
    unparseable_rate: Rate
    route_strict_accuracy: Rate
    route_lenient_accuracy: Rate
    route_walk_strict_accuracy: Rate
    route_walk_lenient_accuracy: Rate
    route_format_violation_rate: Rate
    blocking_barrier_type_accuracy: Rate
    blocking_barrier_accuracy: Rate
    gauge_rr: Optional[GaugeRRStats] = None


class ManifestEntry(BaseModel):
    """SHA-256 entry for a single generated file."""

    path: str
    sha256: str
    size_bytes: int
    pixel_sha256: Optional[str] = None


class Manifest(BaseModel):
    """Deterministic manifest covering all generated artifacts."""

    seed: int
    num_suites: int
    tier: Literal["standard", "hard"] = "standard"
    git_commit: str
    files: List[ManifestEntry]
