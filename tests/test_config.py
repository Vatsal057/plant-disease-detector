from config import CLASS_INFO, CLASS_NAMES, NUM_CLASSES, SEVERITY_COLOR


def test_class_names_match_class_info():
    assert CLASS_NAMES == list(CLASS_INFO)
    assert NUM_CLASSES == len(CLASS_INFO) == 15


def test_every_entry_has_display_description_and_valid_severity():
    for folder, (display, description, severity) in CLASS_INFO.items():
        assert display.strip(), f"{folder} has an empty display name"
        assert len(description) > 20, f"{folder} has a too-short description"
        assert severity in SEVERITY_COLOR, f"{folder} has unknown severity '{severity}'"


def test_severity_palette_is_complete():
    used = {info[2] for info in CLASS_INFO.values()}
    assert used <= set(SEVERITY_COLOR)
    assert set(SEVERITY_COLOR) == {"none", "low", "medium", "high"}


def test_healthy_classes_have_severity_none():
    for folder, (_display, _desc, severity) in CLASS_INFO.items():
        if folder.endswith("healthy"):
            assert severity == "none", f"{folder} should be severity 'none'"
