"""Student profile: the contract every module reads.

Saved to app/data/profile.json. Shanila's ranker and Person 1's filter take this dict.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from dataclasses import field as dc_field

from . import APP_DIR

PROFILE_FILE = APP_DIR / "data" / "profile.json"
DEMO_PROFILE_FILE = APP_DIR / "demo_profile.json"

COUNTRIES = ["US", "Canada", "UK", "Germany", "Australia"]
DEGREES = ["Masters", "PhD"]
ENGLISH_TESTS = ["IELTS", "TOEFL", "PTE", "Duolingo", "None yet"]
GPA_SCALES = {"4.0": 4.0, "10": 10.0, "100 (%)": 100.0}


@dataclass
class Profile:
    field: str = ""
    degree: str = "Masters"
    gpa: float = 0.0
    gpa_scale: float = 4.0
    gpa_4: float = 0.0  # normalised to a 4.0 scale for the models
    english_test: dict = dc_field(default_factory=lambda: {"type": "IELTS", "score": None})
    gre: int | None = None
    gmat: int | None = None
    budget_usd: int = 0  # total yearly budget: tuition + living
    countries: list[str] = dc_field(default_factory=list)
    interests: str = ""
    weights: dict = dc_field(default_factory=lambda: {"fit": 0.4, "admit_chance": 0.3, "cost": 0.2, "post_study_work": 0.1})

    def validate(self) -> list[str]:
        errs = []
        if not self.field.strip():
            errs.append("Tell us the field you want to study.")
        if not (0 < self.gpa <= self.gpa_scale):
            errs.append(f"GPA must be between 0 and {self.gpa_scale:g}.")
        if self.budget_usd <= 0:
            errs.append("Add a yearly budget in USD.")
        if not self.countries:
            errs.append("Pick at least one country.")
        if len(self.interests.strip()) < 3:
            errs.append("Describe your interests in a few words (used to match research areas).")
        return errs

    def normalise(self) -> "Profile":
        self.gpa_4 = round(self.gpa / self.gpa_scale * 4.0, 2) if self.gpa_scale else 0.0
        total = sum(self.weights.values()) or 1.0
        self.weights = {k: round(v / total, 3) for k, v in self.weights.items()}
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def save_profile(p: Profile) -> None:
    PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_FILE.write_text(json.dumps(p.to_dict(), indent=2), encoding="utf-8")


def load_profile() -> Profile | None:
    if PROFILE_FILE.exists():
        return Profile.from_dict(json.loads(PROFILE_FILE.read_text(encoding="utf-8")))
    return None


def load_demo_profile() -> Profile:
    return Profile.from_dict(json.loads(DEMO_PROFILE_FILE.read_text(encoding="utf-8"))).normalise()
