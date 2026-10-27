# 2단계: 전체 구조 파악

목표: Graph IR, MLIR buffer pipeline, native 호출 경계, toolchain 역할을 구체적인 예제로 설명한다.

채점 기준:

- 0점: 모르거나 핵심 방향이 틀림
- 1점: 대략적인 감은 있으나 구체 예제가 없음
- 2점: 예제 기준으로 구조와 이유를 설명함
- 3점: shape, buffer, 호출 경계, 실패 조건까지 설명함

---

## 6. `x @ w + b`의 Graph IR node와 shape

질문:

`x @ w + b`가 Graph IR에서는 어떤 node들로 표현되는가? 각 node의 shape도 같이 말해봐. 예: `x=(2,3)`, `w=(3,2)`, `b=(2,)`.

내 답변:

> 잘 모르겠습니다.

점수: 0 / 3

피드백:

- 이건 반드시 외워야 하는 수준의 핵심 예제다.
- 예상 구조는 다음과 같다.

```text
%0 = input "x" shape=(2, 3)
%1 = input "w" shape=(3, 2)
%2 = input "b" shape=(2,)
%3 = matmul %0, %1 shape=(2, 2)
%4 = add %3, %2 shape=(2, 2)
```

- `b=(2,)`는 output의 마지막 차원에 맞는 bias vector로 broadcast된다.
- 이 구조를 말할 수 있어야 MLIR buffer도 설명할 수 있다.

수정 답변 칸: 최소 3개 종류의 노드를 가집니다. 첫째는 x, w, b 각각의 텐서를 담는 input node를 가집니다. 그리고 x와 w를 입력으로 받는 matmul node가 있으며, 마지막으로 bias를 더하는 add node가 있습니다. 필요 시 중간에 matmul 연산의 결과와 최종 출력 결과를 담아두는 buffer node를 가집니다. 다만 이것은 그래프 단에서 표시가 되는지는 모르겠습니다. 그래프에서 버퍼는 보이지 않고 더 lowering 됐을 때 내부 구현에서만 보일 수 도있습니다. shape의 경우, x가 (2,3)이고 w가 (3, 2)이고 b가 (2)라면 matmul 노드의 결과는 (2,2)가 됩니다. 그리고 bias가 broadcast되어 최종적으로 (2,2)의 output이 나옵니다. 



---

## 7. baseline MLIR에서 중간 buffer가 필요한 이유

질문:

`relu(x @ w + b)`를 baseline MLIR로 낮추면 왜 중간 buffer가 필요한가? `%temp` buffer가 각각 어떤 node 결과를 담는지 설명해봐.

내 답변:

> IR단으로 내려가면 x @ w은 곱셈 IR, +b는 덧셈 IR로 담당하는 연산이 다릅니다. 이에 buffer를 만들어서 이전 연산의 결과를 다음 연산에서 활용 가능하도록 해야합니다. 여기서는 크게 두개의 buffer가 사용됩니다. x@w를 담아서 덧셈 연산에 활용하는 버퍼, 덧셈 결과를 담아 relu 연산에 활용하는 버퍼 입니다.

점수: 2 / 3

피드백:

- 핵심은 잘 잡았음.
- 더 정확히는 `matmul`은 곱셈 IR 하나가 아니라 `m/n/k` 중첩 loop와 reduction으로 낮아진다.
- baseline은 node별 실행 결과를 `memref.alloc()` temp에 물질화한다.
- `relu(x @ w + b)`에서는 보통 matmul 결과 temp와 add 결과 temp가 있고, relu 결과는 output node라 `%out`에 바로 저장된다.

수정 답변 칸: 본 예시에서는 matmul 노드의 결과를 저장하는 buffer와 add 노드의 결과를 저장하는 buffer 2개가 사용됩니다. 각 노드의 실행 결과를 memref.alloc 연산을 사용해 메모리에 일시적으로 저장하고, 다음 연산 노드에서 활용합니다.



---

## 8. native 실행에서 `%out` buffer를 받는 이유

질문:

native 실행 경계에서 왜 함수가 값을 return하지 않고 `%out` buffer를 인자로 받는가? Python list가 바로 native 함수에 전달되지 않는 이유도 같이 설명해봐.

내 답변:

> 제가 여기에 대해선 정확하게 이해하지 못했으나, 제가 이해한바로는 네이티브가 실행되는 C++(통상 파이썬 코드에선)에선 파이썬 리스트를 직접적으로 read하거나 write하는게 안됩니다. 때문에 그 결과를 메모리에 명시하고 파이썬에서 c 라이브러리를 통해 이를 read, write해야합니다. 때문에 아웃풋 버퍼를 별도로 둬야합니다.

점수: 1.5 / 3

피드백:

- 방향은 맞음. native 함수는 Python list 객체의 구조를 알지 못한다.
- 더 정확히는 이 프로젝트는 MLIR memref를 bare pointer calling convention으로 낮추고, `ctypes.POINTER(ctypes.c_float)`를 넘긴다.
- 텐서 return 값은 복잡한 ABI 문제가 생기므로, 호출자가 미리 준비한 contiguous output buffer에 native 함수가 store하는 방식이 단순하다.
- "C++"라기보다는 LLVM/clang으로 만든 native shared library의 C ABI에 가깝다고 말하는 편이 정확함.

수정 답변 칸: Clang으로 만든 native shared library는 Python List에 직접적으로 접근할 수 없기 때문입니다. 그래서 라이브러리 내부에서 값을 받지도 못하고 python으로 return하지도 못합니다. 대신 out buffer를 미리 할당해 그 포인터 주소를 받아, 그곳에 값을 저장하도록 합니다. 



---

## 9. `memref<2x3xf32>`와 row-major flatten

질문:

`memref<2x3xf32>` 같은 MLIR 타입이 native 호출에서는 대략 어떤 메모리 모델로 연결되는가? 여기서 row-major flatten이 왜 등장하는가?

내 답변:

> 여긴 공부가 필요합니다. 전혀 이해를 못했습니다.

점수: 0 / 3

피드백:

- ELI5로 말하면, 2D 표를 native 함수에 넘길 때는 "표 모양"을 넘기는 것이 아니라 "칸들이 일렬로 놓인 메모리의 시작 주소"를 넘긴다.
- `memref<2x3xf32>`는 논리적으로 2행 3열이지만, native 호출에서는 연속된 `float` 6개로 준비한다.
- row-major flatten은 `[row0_col0, row0_col1, row0_col2, row1_col0, row1_col1, row1_col2]` 순서로 펴는 것이다.
- MLIR의 `memref.load %x[%i, %j]`는 내부적으로 `i * num_cols + j` 위치의 float를 읽는 모델로 이해하면 된다.

수정 답변 칸:



---

## 10. MLIR/LLVM CLI toolchain 역할

질문:

`mlir-opt`, `mlir-translate`, `llc`, `clang` 각각의 역할을 한 문장씩 설명해봐.

내 답변:

> mlir-opt는 각 연산이 포함된 Cli 도구입니다. mlir-translate는 이를 LLVM으로 lowering하는 CLI 툴입니다. LLC와 CLang은 정확히 모르겠으나, 파이썬에서 C 라이브러리를 만들기 위한 도구입니다.

점수: 1 / 3

피드백:

- `mlir-opt` 설명이 부정확함. 이 프로젝트에서는 MLIR verifier와 dialect conversion pass 실행에 사용한다.
- `mlir-translate`는 LLVM dialect MLIR을 LLVM IR 텍스트로 번역한다.
- `llc`는 LLVM IR을 object file로 컴파일한다.
- `clang`은 object file을 shared library로 링크한다.
- "파이썬에서 C 라이브러리 만들기"보다 "native shared library를 만들어 ctypes로 로드 가능하게 한다"가 더 정확하다.

수정 답변 칸:



---

## 2단계 총점

- 총점: 4.5 / 15
- 판정: buffer pipeline의 직관은 일부 잡았지만, Graph IR 구체 예제와 native memory model 이해가 약함
- 우선 복습할 것:
  - `x @ w + b`의 node id와 shape
  - `memref`와 contiguous `float*`
  - row-major flatten
  - MLIR/LLVM toolchain의 각 단계
