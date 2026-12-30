"""Outlines in a picture by SAM 3 (``infra/real2sim``), asked of the service ``components/sam3_server.py``."""

from __future__ import annotations

import numpy as np

from pi_embodied_services.utils.sam3_segment import Sam3, decode_mask

#: What one answer is: the mask and how sure SAM 3 is of it, the surest first.
Found = list[tuple[np.ndarray, float]]


class Segmenter:
    def __init__(self, sam3: Sam3):
        self.sam3 = sam3

    def _ask(self, rgb: np.ndarray, least: float, **prompt) -> Found:
        got = self.sam3.segment(rgb, {**prompt, "min_score": least, "all": True})
        out = [(decode_mask(d["mask_png_base64"]), float(d["score"])) for d in got.get("detections", [])]  # fmt: skip
        if any(mask.shape != rgb.shape[:2] for mask, _ in out):
            raise RuntimeError(f"SAM 3 answered a picture of {rgb.shape[:2]} with a mask of another size")  # fmt: skip
        return out

    def named(self, rgb: np.ndarray, words: str, least: float) -> Found:
        """Everything in the picture the words fit."""
        return self._ask(rgb, least, text_prompt=words)

    def at(self, rgb: np.ndarray, row: int, col: int, least: float) -> Found:
        """What the pixel is part of: a part, the thing, the group it is in."""
        return self._ask(rgb, least, point=[int(row), int(col)])
