"""Confidence-tiered routing of detections to the expert queue.

Safeguards beyond a plain two-threshold split:
  * CR/EN species are never auto-verified (a missed or wrong endangered record costs most)
  * threatened species get a lower review threshold (favour recall)
  * a random audit sample of auto-verified items is flagged for spot-checking
  * detections outside the species' documented region (`out_of_range` column) are never auto-verified
  * a low-confidence detection that is backed by a clear pulse train (`n_events` column) goes to an expert as an
    unidentified call instead of being discarded: the detector is sure something is there, only the species is unsure
Thresholds are placeholders: calibrate them on labelled validation data.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

IUCN_WEIGHT = {"CR": 5, "EN": 4, "VU": 3, "NT": 2, "DD": 2, "TBD": 2, "LC": 1, "NE": 1}
AUTO, REVIEW, BACKGROUND = "AUTO_VERIFIED", "EXPERT_REVIEW", "BACKGROUND"


@dataclass
class TriageConfig:
    auto_threshold: float = 0.85
    review_low: float = 0.40
    threatened_review_low: float = 0.25
    never_auto: tuple = ("CR", "EN")
    threatened: tuple = ("CR", "EN", "VU")
    audit_fraction: float = 0.05
    per_species_auto: dict = field(default_factory=dict)   # optional calibrated overrides
    promote_min_events: int = 5    # a detection backed by >= this many pulses is a real call even if the species is unsure
    always_review_species: tuple = ("Unidentified bird",)   # calls the engine found but could not name: always to an expert
    priority_species: tuple = ()   # treated like CR/EN whatever their IUCN status (e.g. Data Deficient but very rare)


def triage(dets: pd.DataFrame, cfg: TriageConfig = None, seed: int = 0) -> pd.DataFrame:
    """dets needs columns: species, confidence. Optional: iucn_status, clip_id."""
    cfg = cfg or TriageConfig()
    df = dets.copy()
    if "iucn_status" not in df:
        df["iucn_status"] = "NE"
    rng = np.random.default_rng(seed)
    tiers, reasons = [], []
    has_oor = "out_of_range" in df
    for r in df.itertuples():
        auto_t = cfg.per_species_auto.get(r.species, cfg.auto_threshold)
        prio = r.species in cfg.priority_species
        low = cfg.threatened_review_low if (prio or r.iucn_status in cfg.threatened) else cfg.review_low
        if r.species in cfg.always_review_species:
            tier, reason = REVIEW, "call detected but species unknown: needs expert ID"
        elif r.confidence >= auto_t and (prio or r.iucn_status in cfg.never_auto):
            tier = REVIEW
            reason = ("high confidence but flagged priority species: never auto-verified" if prio
                      else "high confidence but CR/EN species: never auto-verified")
        elif r.confidence >= auto_t:
            tier, reason = AUTO, "confidence above auto-verify threshold"
        elif r.confidence >= low:
            tier, reason = REVIEW, "uncertain: needs expert confirmation"
        elif "n_events" in df and r.n_events >= cfg.promote_min_events:
            tier, reason = REVIEW, f"clear call sequence ({int(r.n_events)} events) but species uncertain: needs expert ID"
        else:
            tier, reason = BACKGROUND, "below review threshold: archived as background"
        if has_oor and bool(r.out_of_range):
            if tier == AUTO:
                tier, reason = REVIEW, "outside the species' documented range: never auto-verified"
            elif tier == REVIEW:
                reason += "; also outside documented range"
        tiers.append(tier); reasons.append(reason)
    df["tier"], df["reason"] = tiers, reasons
    df["spot_check"] = (df.tier == AUTO) & (rng.random(len(df)) < cfg.audit_fraction)
    df["threat_weight"] = [5 if sp in cfg.priority_species else IUCN_WEIGHT.get(st, 2)
                           for sp, st in zip(df.species, df.iucn_status)]
    # Expert queue first (highest threat, then most promising), then auto-verified, then background
    df["_o"] = df.tier.map({REVIEW: 0, AUTO: 1, BACKGROUND: 2})
    df = df.sort_values(["_o", "threat_weight", "confidence"], ascending=[True, False, False])
    return df.drop(columns="_o").reset_index(drop=True)
