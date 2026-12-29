"""Private immutable records shared by science-test review readers and renderers."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReviewSide:
    """One candidate or reference side of a review section."""

    name: str
    available: bool
    source_paths: tuple[Path, ...] = ()
    run_id: str | None = None


@dataclass(frozen=True)
class ReviewSection:
    """Inputs and runner state for one entity and one candidate/reference pair."""

    entity_kind: str
    entity_name: str
    site: str
    test_id: str
    candidate: ReviewSide
    reference: ReviewSide
    mode: str
    qualification_role: str
    runner_status: str
    layout: str | None = None
    runner_reason: str | None = None
    limits: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReviewFigure:
    """A figure emitted by a review renderer."""

    path: Path
    alt_text: str
    caption: str


@dataclass(frozen=True)
class ReviewValue:
    """A scalar rendered value; ``None`` means absent and zero remains measured."""

    name: str
    value: str | int | float | None
    unit: str | None = None


@dataclass(frozen=True)
class ReviewRenderResult:
    """Content returned by a renderer, with its destination supplied explicitly."""

    destination: Path
    heading: str
    finding: str
    figures: tuple[ReviewFigure, ...] = ()
    values: tuple[ReviewValue, ...] = ()
    source_notes: tuple[str, ...] = ()
