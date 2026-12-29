import dataclasses
import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from meter_ocr.classify import CnnClassifier, make_classifier


@pytest.fixture
def model_path(tmp_path):
    W = np.linspace(-3, 3, 12).astype(np.float32).reshape(1, 12)
    Bv = np.linspace(0, 1, 12).astype(np.float32)
    nodes = [
        helper.make_node("ReduceMean", ["x"], ["m"], axes=[2, 3], keepdims=0),
        helper.make_node("Flatten", ["m"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "W", "B"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 1, 32, 20])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", 12])],
        [helper.make_tensor("W", TensorProto.FLOAT, [1, 12], W.ravel().tolist()),
         helper.make_tensor("B", TensorProto.FLOAT, [12], Bv.tolist())])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    p = tmp_path / "tiny.onnx"
    onnx.save(model, str(p))
    return p


def test_output_and_temperature(model_path):
    crops = np.random.default_rng(0).random((5, 32, 20)).astype(np.float32)
    p1 = CnnClassifier(model_path, 1.0).classify(crops)
    assert p1.shape == (5, 12) and np.allclose(p1.sum(1), 1, atol=1e-5)
    p2 = CnnClassifier(model_path, 3.0).classify(crops)
    assert not np.allclose(p1, p2)
    assert (p2.max(1) < p1.max(1)).all()


def test_sidecar_temperature(model_path):
    (model_path.parent / (model_path.name + ".json")).write_text(json.dumps({"temperature": 2.5}))
    assert CnnClassifier(model_path, 1.0).temperature == 2.5


def test_make_classifier(cfg, model_path):
    with pytest.raises(ValueError):
        make_classifier(dataclasses.replace(cfg, classifier="cnn"))
    c = make_classifier(dataclasses.replace(cfg, classifier="cnn", cnn_model_path=str(model_path)))
    assert isinstance(c, CnnClassifier)
