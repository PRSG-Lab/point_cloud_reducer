from dataclasses import dataclass, field
from typing import Optional

@dataclass
class TextOptions:
    delimiter: str = "auto"  # auto, whitespace, tab, comma
    header_lines: int = 0
    x_col: int = 0
    y_col: int = 1
    z_col: int = 2
    comment: str = "#"

@dataclass
class CloudInfo:
    path: str
    format: str
    count: int
    fields: list[str] = field(default_factory=list)
    crs_wkt: Optional[str] = None
    horizontal_unit: Optional[str] = None
    vertical_unit: Optional[str] = None
    is_geographic: bool = False
    is_geocentric: bool = False
    notes: list[str] = field(default_factory=list)
    record_bytes: int = 0
    metadata: dict = field(default_factory=dict)

@dataclass
class JobConfig:
    input_path: str
    output_dir: str
    mode: str = "ratio"  # ratio or distance
    n: int = 10
    radius: float = 1.0
    tolerance: float = 0.05
    max_trials: int = 12
    memory_mb: int = 2048
    chunk_points: int = 100000
    seed: int = 42
    unit: str = "m"  # m, ft, us-ft, custom
    confirm_cartesian: bool = False
    confirm_z_unit: bool = False
    output_format: str = "same"  # same, las, laz
    text: TextOptions = field(default_factory=TextOptions)
    cancel_file: str = ""
    allow_target_miss: bool = False

    @classmethod
    def from_dict(cls, obj):
        values = dict(obj)
        values["text"] = TextOptions(**values.get("text", {}))
        return cls(**values)

class Cancelled(Exception):
    pass

class CloudError(ValueError):
    pass
