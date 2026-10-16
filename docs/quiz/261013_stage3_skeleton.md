# 3단계: Skeleton 직접 구현 - 인출 연습

목표: use-def 분석과 M5 fusion 조건을 코드 skeleton 기준으로 다시 꺼내 설명한다.

답변 규칙:

- 코드를 완전히 외우려 하지 말고, 각 TODO가 왜 필요한지 먼저 설명한다.
- 모르는 부분은 `모름`이라고 쓰고, 어떤 개념이 막혔는지 적는다.
- 답변 후에는 실제 코드와 비교한다.

---

## 11. `consumer_map(graph)`의 역할

질문:

아래 `consumer_map(graph)` skeleton의 빈칸을 채운다고 가정해봐. 이 함수가 fusion 안전성 판단에 왜 필요한지 설명해봐.

```python
def consumer_map(graph):
    consumers = {node.id: [] for node in graph.nodes}

    for node in graph.nodes:
        for input_node in node.inputs:
            # TODO:
            # 현재 node가 input_node의 값을 사용한다는 사실을 어디에 기록해야 하는가?
            ...

    return consumers
```

답변:


---

## 12. 단일 소비자 조건

질문:

아래 `_fused_add_relu_inputs(graph)` skeleton에서 `use_counts[value_node.id] == 1` 조건이 빠지면 어떤 버그가 생기는가?

```python
def _fused_add_relu_inputs(graph):
    use_counts = consumer_counts(graph)
    fused = set()

    for node in graph.nodes:
        if node.op != "relu":
            continue

        value_node = node.inputs[0]

        # TODO:
        # 어떤 조건을 만족할 때 value_node를 fusion 대상으로 넣어야 하는가?
        # 힌트: op 종류, 소비자 수, shape를 함께 확인한다.
        ...

    return fused
```

답변:



---

## 13. 공유 중간값과 fusion 생략

질문:

아래 모델에서 `linear`를 만드는 `add` node는 왜 fusion되면 안 되는가? "값이 사라진다"보다 더 정확하게, 어떤 후속 node가 어떤 buffer를 읽어야 하는지 설명해봐.

```python
def model(x, w, b):
    linear = x @ w + b
    return linear.relu() + linear
```

답변:



---

## 14. 같은 Graph IR에서 optimize 비교

질문:

`optimize=False`와 `optimize=True`를 같은 Graph IR에 적용해 비교해야 하는 이유는 무엇인가? 서로 다른 graph를 비교하면 어떤 착각이 생길 수 있는가?

답변:



---

## 15. M5 fusion의 정확한 성격

질문:

M5에서 만든 fusion은 "graph rewrite pass"인가, "MLIR emission 단계의 실행 계획 표시"에 가까운가? 지금 구현을 과장하지 않고 정확히 표현해봐.

답변:
