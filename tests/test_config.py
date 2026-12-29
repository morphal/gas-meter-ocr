import json

import pytest

from meter_ocr.config import Config, load_config


def test_config_roundtrip(tmp_path):
    cfg = load_config()
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg.to_dict()))
    cfg2 = load_config(p)
    assert cfg2.to_dict() == cfg.to_dict()
    assert cfg2.n_digits == 7 and cfg2.canvas_size == (352, 112)


def test_unknown_key_raises(tmp_path):
    p = tmp_path / "config.json"
    p.write_text('{"nope": 1}')
    with pytest.raises(ValueError):
        load_config(p)


@pytest.mark.parametrize("key,value", [
    ("canvas_size", [8, 8]), ("canvas_size", [352, 10]), ("canvas_size", [63, 112]),
    ("canvas_size", [0, 0]), ("canvas_size", [-5, 100]), ("canvas_size", [352.5, 112]),
    ("canvas_size", [352, 11]), ("canvas_size", [352, 16]), ("canvas_size", [352, 23]),
    ("canvas_size", [64, 23]), ("canvas_size", [True, 112]),
    ("crop_size", [1, 1]), ("crop_size", [0, 32]), ("crop_size", [7, 32]),
    ("crop_size", [20, 11]),
])
def test_too_small_canvas_or_crop_is_a_value_error(tmp_path, key, value):
    d = load_config().to_dict()
    d[key] = value
    p = tmp_path / "config.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match=key):
        load_config(p)


@pytest.mark.parametrize("crop", [[1, 1], [0, 32], [7, 32], [20, 11], [7, 12], [8, 11], [4, 12],
                                  [8.0, 12], [-8, 12]])
def test_too_small_crop_is_rejected_for_the_cnn_classifier_too(tmp_path, crop):
    """r5: the segment classifier now demands exactly (20, 32), so the minimum-size check is
    only reachable through another classifier."""
    d = load_config().to_dict()
    d["classifier"], d["cnn_model_path"], d["crop_size"] = "cnn", "model.onnx", crop
    p = tmp_path / "config.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="crop_size"):
        load_config(p)


def test_smallest_allowed_canvas_and_crop_load(tmp_path):
    d = load_config().to_dict()
    d["canvas_size"], d["crop_size"] = [64, 24], [8, 12]
    d["classifier"] = "cnn"                 # the segment sampler fixes the crop (see below)
    d["cnn_model_path"] = "model.onnx"
    p = tmp_path / "config.json"
    p.write_text(json.dumps(d))
    assert load_config(p).canvas_size == (64, 24)
    d["classifier"], d["cnn_model_path"] = "segment", None
    d["crop_size"] = [20, 32]
    p.write_text(json.dumps(d))
    assert load_config(p).canvas_size == (64, 24)


@pytest.mark.parametrize("key,value", [
    ("crop_size", [8, 12]), ("crop_size", [21, 32]), ("crop_size", [20, 33]),
    ("crop_size", [40, 64]), ("cell_margin", 0.19), ("cell_margin", 0.21),
    ("cell_margin", 0.0), ("cell_margin", 0.3),
])
def test_segment_classifier_needs_its_crop_geometry(tmp_path, key, value):
    """r5 F3: classify.SLICES are written for a 20 x 32 crop with margin 0.20; other values make
    the sampler read the wrong pixels without any error."""
    import dataclasses
    from meter_ocr.pipeline import MeterReader
    d = load_config().to_dict()
    d[key] = value
    p = tmp_path / "config.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match=key):
        load_config(p)
    with pytest.raises(ValueError, match=key):
        MeterReader(dataclasses.replace(load_config(), **{key: tuple(value) if isinstance(
            value, list) else value}))
    # the cnn classifier does not use the slices, so the check does not apply to it
    from meter_ocr.config import validate_config
    validate_config(dataclasses.replace(load_config(), classifier="cnn", **{key: tuple(value)
                    if isinstance(value, list) else value}))


def test_segment_slices_match_the_geometry_the_check_demands():
    from meter_ocr.classify import SLICES
    from meter_ocr.config import SEGMENT_CROP, SEGMENT_MARGIN
    from meter_ocr.segments import derive_slices
    assert derive_slices(*SEGMENT_CROP, SEGMENT_MARGIN) == SLICES


def test_reader_rejects_a_bad_config_object():
    import dataclasses
    from meter_ocr.pipeline import MeterReader
    with pytest.raises(ValueError):
        MeterReader(dataclasses.replace(load_config(), canvas_size=(8, 8)))


def test_shipped_configs_hold_the_defaults():
    """The two config.json files are written by the calibration tools from Config(): only the
    values the calibration measures (aspect range, ring limit) may differ from the defaults.
    A hand edit of a policy value in either file fails here."""
    from meter_ocr.config import DEFAULT_DIR
    from conftest import SYNTH_CFG
    ref = Config().to_dict()
    for path in (DEFAULT_DIR / "config.json", SYNTH_CFG):
        d = json.loads(path.read_text(encoding="utf-8"))
        assert set(d) == set(ref), path
        diff = {k for k in ref if d[k] != ref[k]}
        assert diff <= {"aspect_range", "contour_ring_max"}, (path, diff)
    cfg = load_config()
    assert cfg.glare_pin_min_q == 0.8 and cfg.locator_disagree == 0.03
    assert cfg.glare_neighbour_p == 0.95 and cfg.free_min_p == 0.8 and cfg.strict_glare_pin
    assert cfg.pinned_min_q_noage == 0.3


def _bad_cfg(**kw):
    import dataclasses
    from meter_ocr.config import validate_config
    validate_config(dataclasses.replace(load_config(), **kw))


@pytest.mark.parametrize("key", ["free_floor", "pinned_floor", "conf_accept", "temperature",
                                 "prob_floor", "default_max_delta_m3", "glare_rel", "seg_beta"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_config_values_are_rejected(tmp_path, key, bad):
    """r6: JSON NaN/Infinity parse in Python; `free_floor: NaN` used to disable the free-cell
    guard silently."""
    d = load_config().to_dict()
    d[key] = bad
    p = tmp_path / "config.json"
    p.write_text(json.dumps(d))          # writes NaN / Infinity
    with pytest.raises(ValueError, match=key):
        load_config(p)
    with pytest.raises(ValueError, match=key):
        _bad_cfg(**{key: bad})


def test_non_finite_tuple_entry_is_rejected():
    with pytest.raises(ValueError, match="aspect_range"):
        _bad_cfg(aspect_range=(2.3, float("nan")))


@pytest.mark.parametrize("kw", [
    dict(prob_floor=0.0), dict(prob_floor=1.0), dict(prob_floor=-0.1), dict(prob_floor=2.0),
    dict(temperature=0.0), dict(temperature=-1.0),
    dict(decimals=-1), dict(decimals=7), dict(decimals=9),
    dict(n_digits=3, decimals=3),
    dict(seg_lo=0.65, seg_hi=0.65), dict(seg_lo=0.7, seg_hi=0.2),
    dict(pinned_floor=-0.01), dict(pinned_floor=1.01), dict(free_floor=1.5),
    dict(conf_accept=1.1), dict(free_min_p=-1.0), dict(pinned_min_q_noage=2.0),
    dict(glare_neighbour_p=1.5), dict(glare_pin_min_q=-0.5),
    dict(default_max_delta_m3=0.0), dict(default_max_delta_m3=-3.0),
])
def test_config_range_rules(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        _bad_cfg(**kw)


def test_range_rules_through_load_config(tmp_path):
    d = load_config().to_dict()
    d["prob_floor"] = 0
    p = tmp_path / "config.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="prob_floor"):
        load_config(p)


@pytest.mark.parametrize("classifier", ["segment", "cnn"])
@pytest.mark.parametrize("margin", [-0.01, 0.5, 0.7, float("nan")])
def test_cell_margin_range_for_every_classifier(classifier, margin):
    with pytest.raises(ValueError, match="cell_margin"):
        _bad_cfg(classifier=classifier, cell_margin=margin)


def test_documented_extremes_stay_valid():
    _bad_cfg(glare_pin_min_q=2.0, free_min_p=0.0, glare_neighbour_p=0.0,
             pinned_min_q_noage=0.0, free_floor=0.0)
