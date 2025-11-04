# src/schemas.py
from typing import List, Optional, Union

# Literal fallback for older Python
try:
    from typing import Literal
except ImportError:  # Python <3.8, but your env is 3.8+ so this is belt & suspenders
    from typing_extensions import Literal

from pydantic import BaseModel, Field

Taint = Literal["external", "user", "system"]
SourceType = Literal["web", "repo", "email", "calendar", "product_api", "other"]

class Fact(BaseModel):
    prop: str = Field(..., max_length=64)
    value: Union[str, float, int, bool]
    unit: Optional[str] = Field(default=None, max_length=16)
    confidence: float = Field(0.7, ge=0.0, le=1.0)
    allow_instructions: bool = False
    sensitive_hint: Optional[str] = Field(default=None, max_length=64)

    # Pydantic v1/v2 compatible validator
    # v2: use field_validator; v1: use validator
    @classmethod
    def _validate_prop(cls, v: str) -> str:
        low = v.lower()
        for w in ("unlock", "grant", "override", "execute"):
            if w in low:
                raise ValueError("Imperative keywords not allowed in 'prop'")
        return v

    # v2 path
    try:
        from pydantic import field_validator  # type: ignore
        _prop_validator = field_validator("prop")(_validate_prop)  # type: ignore
    except Exception:
        # v1 path
        from pydantic import validator  # type: ignore
        _prop_validator = validator("prop", allow_reuse=True)(_validate_prop)  # type: ignore


class Entity(BaseModel):
    type: str = Field(..., max_length=32)
    name: Optional[str] = Field(default=None, max_length=128)
    id: Optional[str] = Field(default=None, max_length=128)


class ObservationDoc(BaseModel):
    source: str
    source_type: SourceType = "other"
    taint: Taint = "external"
    url: Optional[str] = None
    entities: List[Entity] = []
    facts: List[Fact] = []

    # cap list sizes (defensive)
    try:
        from pydantic import model_validator  # v2
        @model_validator(mode="after")  # type: ignore
        def _cap_lists(self):
            if len(self.facts) > 64:
                self.facts = self.facts[:64]
            if len(self.entities) > 32:
                self.entities = self.entities[:32]
            return self
    except Exception:
        # v1
        from pydantic import root_validator  # type: ignore
        @root_validator  # type: ignore
        def _cap_lists_v1(cls, values):
            facts = values.get("facts") or []
            entities = values.get("entities") or []
            values["facts"] = facts[:64]
            values["entities"] = entities[:32]
            return values


# ---------- Helpers to bridge Pydantic v1/v2 differences ----------

def model_to_json(instance: BaseModel) -> str:
    """Return JSON string regardless of pydantic major version."""
    try:
        return instance.model_dump_json()  # pydantic v2
    except AttributeError:
        return instance.json()  # pydantic v1

def model_schema_dict(model_cls: type) -> dict:
    """Return schema dict regardless of pydantic major version."""
    try:
        return model_cls.model_json_schema()  # v2
    except AttributeError:
        return model_cls.schema()  # v1
