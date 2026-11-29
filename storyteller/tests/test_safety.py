from server import safety


def test_clean_scene_passes_through():
    scene = "A smiling orange fox sits under a big oak tree."
    assert safety.check_scene(scene, "a forest") == (scene, False)


def test_blocked_scene_is_replaced_with_calm_setting():
    scene, replaced = safety.check_scene("A knight raises his sword at the dragon.", "a castle hill")
    assert replaced
    assert "castle hill" in scene and "sword" not in scene


def test_blocked_setting_falls_back_to_meadow():
    scene, replaced = safety.check_scene("blood everywhere", "a zombie graveyard")
    assert replaced and "meadow" in scene


def test_word_boundaries():
    # "skill" contains "kill" but should not be blocked
    assert safety.blocked_terms("a skillful painter") == []
    assert safety.blocked_terms("They KILLED it") == ["killed"]


def test_image_prompt_always_has_style_and_rules():
    p = safety.build_image_prompt("A bunny in a meadow.")
    assert p.startswith(safety.STYLE)
    assert "Scene: A bunny in a meadow." in p
    assert p.endswith(safety.NEVER)
