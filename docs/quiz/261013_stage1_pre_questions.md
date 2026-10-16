# 1단계: 사전 질문과 배경 이해

목표: 전체 파이프라인의 큰 그림, 직접 구현 범위, 검증 기준을 면접 상황에서 설명할 수 있게 만든다.

채점 기준:

- 0점: 모르거나 핵심 방향이 틀림
- 1점: 용어는 맞지만 단계나 책임 경계가 흐림
- 2점: 단계별 역할과 이유를 대체로 설명함
- 3점: 실패 케이스와 과장 방지까지 설명함

---

## 1. 전체 파이프라인 설명

질문:

이 프로젝트의 전체 파이프라인을 `Tensor API -> Graph IR -> MLIR -> LLVM IR -> native 실행` 순서로 설명해봐. 면접관이 "PyTorch나 JAX가 다 해주는 걸 왜 직접 만들었나요?"라고 물으면 뭐라고 답할 건가?

내 답변:

> 처음 곱셉 및 덧셈 연산을 실행하면 그 연산을 Tensor API라는 파이썬 인터페이스로 받습니다. 그리고 emitter를 거쳐 GraphIR이라는 자체 IR을 생성합니다. 이는 파이토치의 계산 그래프와 유사한 형태입니다. 이후 lowering을 통해 각각의 Graph IR이 MLIR 형태로 변환됩니다. 여기서 fusion pass 등 다양한 pass를 통해 lowering 과정을 거쳐 loop IR형태로 변환되고, 최종적으로 LLVM IR로 변환됩니다. 이후 LLVM에서 Native 코드로 변환됩니다.

점수: 1.5 / 3

피드백:

- 큰 순서는 대체로 맞지만 `emitter를 거쳐 Graph IR 생성`은 순서가 틀림.
- 정확한 순서는 `Tensor API 연산 오버로드/trace -> NodeGraph 생성 -> emitter가 Graph IR을 MLIR 텍스트로 변환`이다.
- "fusion pass 등 다양한 pass"라는 표현은 과장될 수 있음. 현재 fusion은 독립 MLIR pass가 아니라 `emit_mlir(..., optimize=True)`에서 실행 계획처럼 처리된다.
- 면접 답변에는 "기존 컴파일러보다 빠르게 만들기 위해서가 아니라, graph capture, shape inference, lowering, fusion 판단의 내부 구조를 직접 이해하기 위해 만들었다"가 들어가야 함.

다시 답변할 때 포함할 키워드:

- 연산을 즉시 계산하지 않고 node로 기록
- NodeGraph는 자체 IR
- emitter가 MLIR `func/scf/arith/memref` 텍스트 생성
- MLIR/LLVM CLI는 verifier, lowering, codegen 담당
- 직접 구현과 외부 도구 경계

수정 답변 칸:



먼저 사용자가 텐서 API라고 하는 뒤 정의된 그 인터페이스로 전체 연산을 작성을 합니다. 그러면은 트레이스라고 하는 그래프 캡처 모듈이 그 텐서 API의 전체 흐름을 보고 노드 그래프라고 하는 자체의 그래프 IR 형태로 변환을 합니다. 그러고 나서 에미타워를 이용을 해서 이 노드 그래프를 MLIR 형태 뭐 여러 펑션들로 변환을 하게 됩니다. 그러고 나서 이제 MLIL에서 제공하는 각종 펑션을 통해서 LLVM으로 러링되는 그런 전체적인 프로세스를 가지고 있습니다. 



---

## 2. trace와 FakeTensor/front-end 개념

질문:

`trace()`는 실제 텐서 값을 계산하지 않는데, 그럼 무엇을 계산하거나 기록하는가? 이 방식이 FakeTensor나 compiler frontend 개념을 이해하는 데 왜 도움이 되는가?

내 답변:

> 텐서의 data type이나 shape등 메타 정보를 기록합니다. 이를 바탕으로 텐서의 흐름을 트래킹할 수 있습니다. 이런한 형태를 Fake Tensor라고 부릅니다.

점수: 1.5 / 3

피드백:

- shape/dtype metadata를 말한 것은 좋음.
- 하지만 `trace()`가 기록하는 핵심은 metadata만이 아니라 `input`, `constant`, `add`, `matmul`, `relu` node와 edge 관계다.
- FakeTensor와 비슷한 점은 "실제 데이터를 계산하지 않고 shape/dtype 같은 메타데이터로 연산 가능성을 검사한다"는 점.
- 다만 이 프로젝트의 Tensor가 PyTorch FakeTensor 자체는 아니다. "FakeTensor 원리의 축소판" 정도로 표현해야 정확함.

다시 답변할 때 포함할 키워드:

- 실제 값이 아니라 연산 그래프 기록
- node, input edge, shape, dtype
- compiler frontend는 사용자의 표현식을 IR로 바꾸는 단계
- FakeTensor 전체 구현은 아님

수정 답변 칸:

맞습니다. 트레이스는 실제 텐서 값을 계산하지 않습니다. 트레이스의 역할은 크게 두 가지가 있습니다. 

첫 번째로 특정 텐서에 데이터 타입 셰이프 등을 고려를 해서 셰프 등을 고려해서 이 연산이 제대로 쭉 진행되는지 확인하는 단계가 있고요. 그리고 두 번째로는 전체적인 뭐 인풋 컨스턴트 뭐 애드 맨몰 등의 연산들을 노드와 엣지 형태의 계산 그래프 형태로 바꿔 주는 작업이 있습니다. 그래서 요 개념은 파이토치에서 전자의 경우 파이토치의 페이크 텐서와 매우 유사한 개념으로 볼 수 있고요. 

그 후자. 그 사용자가 작성을 한 이 내용을 너도 그래. 너도 그래프나? 어 가용 가능한 IR 형태로 변환을 해 준다는 점에서 예 컴 파일러의 프론트엔드와 매우 유사한 개념으로 볼 수 있습니다. 

---

## 3. shape/dtype 검사를 MLIR 전에 하는 이유

질문:

shape/dtype 검사는 왜 MLIR 생성 전에 해야 하나? 예를 들어 잘못된 `matmul` shape를 MLIR까지 내려보내면 어떤 문제가 생기는가?

내 답변:

> 이건 잘 모르겠습니다.

점수: 0 / 3

피드백:

- 이 질문은 M2의 핵심이다.
- ELI5로 말하면, 요리하기 전에 재료 크기가 맞는지 확인하는 단계다. 행렬곱에서 `(M, K) @ (K, N)`의 안쪽 `K`가 같지 않으면 어떤 반복 범위로 계산해야 할지 정할 수 없다.
- 구현 관점에서는 MLIR emitter가 loop bound와 `memref.load` index를 생성해야 하므로 shape가 틀리면 잘못된 MLIR, verifier 실패, 또는 더 늦은 단계의 애매한 오류로 이어진다.
- 그래서 사용자에게는 Graph IR/shape inference 단계에서 명확한 오류를 주는 편이 좋다.

다시 답변할 때 포함할 키워드:

- compile 전에 의미 오류를 빠르게 거절
- matmul inner dimension 불일치
- loop bound와 memref type 생성 불가
- 낮은 단계의 애매한 toolchain error 방지

수정 답변 칸:

예를 들어서 맨멀처럼 이 셰프가 있지 않으면은 아예 연산이 성립되지 않는 경우에는 이게 뒤에서 문제가 발견됐을 때 다시 제빌드를 해야 되는 문제가 있습니다. 그렇게 되면 전체적인 실행 시간이 또 길어지는 문제가 있기 때문에 이런 것들은 사전에 미리 검사를 하는 게 더 좋고요. 뭐 예를 들어서 맨멀 쉐이프를 잘못 내려보낸다면은 보통 앞에 행렬이 뭐 MK? 

그리고 뒤에 행렬이 KN인데 요 K가 서로 맞지 않는 문제가 있겠죠. 이제 그런 경우에는 아예 연산 자체가 성립되지 않기 때문에 에러가 발생하는 문제가 있을 수 있고 그리고 구현적인 관점에서 볼 때 이런 멘멀 연산은 결국에는 루프IR의 형태로 표현이 되게 됩니다. 그래서 속도를 개선하기 위해서는 이 루프IR의 바운드를 미리 상수 형태로 정해 주는 게 좋은데 이제 이런 것들을 요런. 앞서 타입 검사? 또는 쉐입 검사 과정에서 캡처를 해서 그걸 상수로 만들어 두는 게 속도 개선에 더욱 도움이 됩니다. 



---

## 4. interpreter가 필요한 이유

질문:

interpreter는 왜 필요했나? 이미 native 실행까지 되는데 interpreter 기준값을 계속 유지하는 이유를 설명해봐.

내 답변:

> 컴파일러가 제대로 실행을 했는지 교차 검증을 할 목적으로 interpreter를 뒀습니다. 파이토치에서는 eager모드가 이에 해당합니다.

점수: 2 / 3

피드백:

- 핵심은 맞음. interpreter는 reference oracle 역할이다.
- 더 정확히는 같은 Graph IR을 interpreter와 compiled native 경로가 함께 소비하므로, lowering/codegen이 의미를 바꾸지 않았는지 비교할 수 있다.
- PyTorch eager와 비유할 수는 있지만, 이 프로젝트 interpreter는 PyTorch eager가 아니라 자체 Graph IR evaluator다.

다시 답변할 때 포함할 키워드:

- 기준값 reference
- lowering/native 실행의 의미 보존 검증
- 같은 Graph IR을 두 실행 경로로 평가
- fusion 전후 정확성 확인

수정 답변 칸:

인터프린터가 필요한 이유는 결국엔 이 컴 파일 모드의 레퍼런스용으로 필요하다고 생각합니다. 어떻게 보면 최종적으로 코드젠까지 갔을 때 이 전체적인 프로세스가 우리가 의도한 대로 제대로 됐는지 인터프리터가 있으면은 그거는 우리가 최소한의 그 프로세스 정확도를 담보를 할 수 있는데 컴 파일 모드에서는 아무래도 그 중간 IR들이 제대로 했는지 확인하기 힘들다 보니까 그 결과가 서로 같은지를 보고 비교를 해야 됩니다. 그래서 이렇게 레퍼런스 비교용으로 활용을 할 수 있습니다. 

---

## 5. 직접 구현한 범위와 외부 toolchain 경계

질문:

이 프로젝트에서 "직접 구현한 것"과 "기존 도구에 맡긴 것"을 구분해봐. 특히 MLIR/LLVM 쪽에서 어디까지가 네 구현이고, 어디부터가 외부 toolchain인가?

내 답변:

> TensorAPI와 GraphIR, 이를 MLIR로 변환하는 emitter들은 제가 구현했습니다. 이후 각종 lowering pass 들은 기존의 MLIR CLI를 사용했습니다. 다만 fusion pass는 제가 직접 구현했습니다.

점수: 2 / 3

피드백:

- 방향은 좋음.
- 보완할 점은 "fusion pass"라는 표현이다. 현재는 별도 pass infrastructure가 아니라 emitter 내부에서 단일 소비자 `add -> relu`를 fused lowering하는 방식이다.
- 직접 구현 범위에는 shape/dtype 규칙, interpreter, use-def 분석, ctypes native 호출 wrapper도 포함하는 것이 좋다.
- 외부 toolchain은 MLIR verifier/lowering, LLVM IR 변환, object/shared library build를 담당한다.

다시 답변할 때 포함할 키워드:

- 직접 구현: Tensor API, NodeGraph, shape rules, interpreter, use-def, emitter, fusion 판단, 호출 wrapper
- 외부 도구: `mlir-opt`, `mlir-translate`, `llc`, `clang`
- 자체 MLIR dialect나 C++ pass plugin은 만들지 않음
- fusion은 제한적 emitter-level optimization

수정 답변 칸:

제가 직접 구현을 한 내용은 사용자가 직접 작성할 텐서 API. 그리고 그거 그리고 로드그래프라는 자체 그래프 아예 그리고 이 둘을 각각 연결하는 트레이스 함수와 에m를 직접 작성을 했습니다. 그리고 에m 단계에서는 퓨전 여부를 직접 판단을 해서 최적화하는 별도의 퓨전 최적화 로직을 추가로 구현을 했습니다. 

그 외에도 인터프리터 유전 F 등등을 구현을 했습니다. 그리고 그 외에 외부 라이브러리로 사용을 한 거는 어 MLIR 프롬프트 MRIR 트랜슬레이트 LMVM LFMIR을 변환하는 각종 요구 함수들을 사용을 하였습니다. 

---

## 1단계 총점

- 총점: 7 / 15
- 판정: 큰 흐름은 잡았지만, 면접 답변으로는 아직 단계 경계가 섞여 있음
- 우선 복습할 것:
  - `trace`와 `emitter`의 순서
  - Graph IR이 무엇을 담는지
  - shape/dtype 검사를 낮은 단계 전에 하는 이유
  - "직접 만든 pass"라고 말할 때의 과장 위험
