"""Kid-safety layers that sit around the models.

Safety is layered so no single component has to be perfect:

1. The director prompt (director.py) tells Claude to soften anything scary,
   drop anything inappropriate, and describe one simple scene.
2. `check_scene` below is a deterministic backstop: if a scene description
   still contains a word we never want in a picture, it is replaced with a
   calm, generic version of the setting instead of being drawn.
3. `build_image_prompt` wraps every scene in a fixed picture-book style and a
   list of things the image must never contain, so the image model is steered
   the same way no matter what the scene text says.
4. The image API's own moderation stays on (see providers.py).
"""

from __future__ import annotations

import re

STYLE = (
    "A soft, warm children's picture-book illustration in gentle watercolor and "
    "crayon style. Rounded friendly shapes, bright cheerful pastel colors, "
    "simple uncluttered composition with one clear focal point and a plain "
    "background. Characters have big kind eyes and happy or curious expressions. "
    "Suitable for toddlers and young children."
)

NEVER = (
    "Absolutely no text, letters, words or numbers in the image. "
    "Nothing scary, dark, gory, violent or threatening: no weapons, blood, "
    "injuries, fire damage, monsters with sharp teeth, angry faces, skulls or "
    "shadowy figures. No realistic photography. Fully clothed, wholesome, "
    "family-friendly content only."
)

# Words that should never reach the image model even after Claude rewrites the
# scene. Matched on word boundaries, case-insensitively. Kept short on purpose:
# Claude does the nuanced work; this list only catches obvious slips.
_BLOCKED = [
    "blood", "bloody", "gore", "gory", "corpse", "dead body", "kill", "killed",
    "killing", "murder", "stab", "stabbed", "gun", "guns", "rifle", "pistol",
    "knife", "knives", "sword", "weapon", "weapons", "bomb", "explosion",
    "skull", "skeleton", "demon", "devil", "zombie", "torture", "horror",
    "terrifying", "nude", "naked", "sexy", "drunk", "beer", "wine", "cigarette",
    "drugs", "suicide", "wound", "injured", "scream", "screaming",
]
_BLOCKED_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in _BLOCKED) + r")\b", re.IGNORECASE)


def blocked_terms(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in _BLOCKED_RE.finditer(text)})


def check_scene(scene: str, setting: str) -> tuple[str, bool]:
    """Return (scene_to_draw, was_replaced)."""
    if not blocked_terms(scene):
        return scene, False
    calm_setting = setting if setting and not blocked_terms(setting) else "a sunny meadow"
    return f"A calm, peaceful picture of {calm_setting}, with soft clouds and flowers.", True


def build_image_prompt(scene: str) -> str:
    return f"{STYLE}\n\nScene: {scene}\n\n{NEVER}"
