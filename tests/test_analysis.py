from __future__ import annotations

import pytest

from tiny_tensor_compiler import consumer_counts, format_use_def, format_use_def_node, trace


def test_consumer_counts_records_how_many_times_each_node_is_used() -> None:
    # 목적: fusion 안전 조건의 첫 재료인 "각 node 결과가 몇 번 소비되는가"를 검증한다.
    # 실패하면 production 쪽 use-def 분석이 graph edge를 놓치거나 중복 소비를 잘못 세는 것이다.
    # 제외: 실제 fusion 변환. 이 테스트는 최적화 전에 필요한 분석 단계만 다룬다.
    def model(x, w, b):
        linear = x @ w + b
        return linear.relu() + linear

    graph, _ = trace(model, {"x": (2, 3), "w": (3, 2), "b": (2,)})

    assert consumer_counts(graph) == {
        0: 1,
        1: 1,
        2: 1,
        3: 1,
        4: 2,
        5: 1,
        6: 0,
    }


def test_format_use_def_prints_mlir_style_blocks() -> None:
    # 목적: 사용자가 fusion 후보를 MLIR/SSA에 가까운 구조로 공부할 수 있는 산출물 형식을 고정한다.
    # 실패하면 production 쪽 pretty 출력이 def, users, use_count 중 하나를 누락한 것이다.
    # 제외: 이미지 출력과 MLIR 생성. 이 테스트는 텍스트 분석표만 검증한다.
    graph, _ = trace(lambda x, w, b: (x @ w + b).relu(), {"x": (2, 3), "w": (3, 2), "b": (2,)})

    table = format_use_def(graph)

    assert "%0 = tt.input {name = \"x\"} : tensor<2x3xf32>" in table
    assert "    %3 = tt.matmul(%0, %1) : tensor<2x2xf32>" in table
    assert "%4 = tt.add(%3, %2) : tensor<2x2xf32>" in table
    assert "    %5 = tt.relu(%4) : tensor<2x2xf32>" in table
    assert "%5 = tt.relu(%4) : tensor<2x2xf32>\n  users:\n    <no users>\n  use_count = 0" in table


def test_format_use_def_node_extracts_one_definition_block() -> None:
    # 목적: uses=2 같은 핵심 사례만 따로 떼어 예제 산출물로 저장할 수 있게 한다.
    # 실패하면 production 쪽 단일 node 발췌가 잘못된 consumer 목록을 보여주는 것이다.
    # 제외: 전체 graph 출력. 이 테스트는 특정 def 하나의 users 블록만 검증한다.
    def model(x, w1, b1, w2):
        hidden1 = (x @ w1 + b1).relu()
        return hidden1 @ w2 + b1

    graph, _ = trace(model, {"x": (2, 3), "w1": (3, 4), "b1": (4,), "w2": (4, 4)})

    excerpt = format_use_def_node(graph, 2)

    assert "# Use-def excerpt (MLIR-style)" in excerpt
    assert "%2 = tt.input {name = \"b1\"} : tensor<4xf32>" in excerpt
    assert "    %5 = tt.add(%4, %2) : tensor<2x4xf32>" in excerpt
    assert "    %8 = tt.add(%7, %2) : tensor<2x4xf32>" in excerpt
    assert "  use_count = 2" in excerpt


def test_format_use_def_node_rejects_unknown_node_id() -> None:
    # 목적: 존재하지 않는 node 발췌 요청을 조용히 빈 출력으로 넘기지 않게 한다.
    # 실패하면 예제 생성기가 잘못된 node id를 사용해도 알아차리기 어렵다.
    graph, _ = trace(lambda x: x.relu(), {"x": (1,)})

    with pytest.raises(KeyError, match="unknown node id"):
        format_use_def_node(graph, 999)
