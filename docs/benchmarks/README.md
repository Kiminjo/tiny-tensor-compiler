# M6 CPU 벤치마크

쉽게 말하면, **같은 문제를 다섯 실행기에 풀게 하고 답을 먼저 채점한 다음 시간을 잰다.**
정확성에 실패하면 시간 표본을 기록하지 않는다.

## 2026-11-04 공통 emitter 기준 재측정

`docs/benchmarks/m6-refresh-2026-11-04/`의 JSON 18개는 3개 워크로드 × 3개 크기를
기본 순서와 역순으로 각각 새 Python 프로세스에서 측정한 결과다. 모든 파일의 5개 실행
경로, 총 90개 결과가 허용 오차 안에서 정확했고, 각 결과에 워밍업 5회 뒤 30개 원시
표본이 있다. macOS 26.5.1, Apple M1 arm64, Python 3.12.4, NumPy 2.5.3,
PyTorch 2.14.1, JAX 0.11.2, Homebrew LLVM 23.1.1에서 측정했다.
`OMP_NUM_THREADS=1`, `JAX_PLATFORMS=cpu`, `CC=/usr/bin/clang`, `CXX=/usr/bin/clang++`을
지정했다. 실제 모든 backend의 스레드 수와 디스크 컴파일 캐시는 별도로 통제하지 않았다.

아래 값은 µs/호출 중앙값이며 `기본/역순` 순서다. 각 파일의 `backend_order`,
`samples_ns`, `first_use_ns`, 오차값으로 측정 조건과 원시 결과를 확인할 수 있다.

| 워크로드 | 크기 | 자체 off | 자체 on | PyTorch eager | Inductor | JAX/XLA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| relu_add | small | 4.1/2.8 | 2.6/7.2 | 1.5/1.5 | 13.9/14.6 | 4.2/4.3 |
| relu_add | medium | 12.5/14.8 | 3.9/12.7 | 2.0/1.8 | 14.2/14.6 | 4.8/4.6 |
| relu_add | large | 14.5/14.6 | 13.5/11.0 | 5.1/5.2 | 19.6/17.4 | 9.7/14.7 |
| matmul | small | 7.6/3.2 | 3.6/6.1 | 1.0/1.0 | 15.0/16.3 | 4.4/4.8 |
| matmul | medium | 48.3/110.1 | 46.0/113.4 | 1.5/1.7 | 17.5/18.0 | 18.3/16.5 |
| matmul | large | 1253.1/1705.5 | 1207.2/1388.8 | 5.6/5.2 | 22.0/21.2 | 77.3/76.7 |
| mlp2 | small | 3.4/3.4 | 7.0/3.5 | 4.4/4.3 | 23.8/19.3 | 5.3/5.8 |
| mlp2 | medium | 257.5/154.4 | 277.8/103.9 | 6.8/6.9 | 28.9/25.3 | 33.3/28.7 |
| mlp2 | large | 2448.9/2505.8 | 2505.6/2459.5 | 21.4/21.4 | 42.9/36.2 | 126.6/128.3 |

`relu_add`와 `mlp2`의 자체 on 경로에는 이제 `add -> relu` 융합이 적용된다.
단독 `matmul`에는 적용되지 않는다. `relu_add` small의 자체 on은 기본/역순에서
2.6/7.2 µs, `mlp2` medium은 277.8/103.9 µs로 크게 변했다. 따라서 융합의 구조적
효과와 정확성은 확인했지만 안정적인 실행시간 개선은 확인하지 못했다. 최초 사용
시간도 프레임워크 캐시 상태를 완전히 격리하지 않았으므로 냉시작 성능으로 읽지 않는다.

동일 조건의 한 파일은 다음 명령으로 재현한다. 나머지는 `--workload`와 `--size`를
바꾼다. 역순 파일은 `run_benchmark(..., backends=("jax_xla", "inductor",
"torch_eager", "native_on", "native_off"))`로 실행했으며, 결과의 `backend_order`에
실제 순서가 기록되어 있다.

```bash
uv sync --group benchmark
PATH=/opt/homebrew/opt/llvm/bin:$PATH CC=/usr/bin/clang CXX=/usr/bin/clang++ \
  OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu uv run --group benchmark \
  python -m tiny_tensor_compiler.benchmark --workload mlp2 --size small \
  --repeats 30 --warmups 5 \
  --output docs/benchmarks/m6-refresh-2026-11-04/mlp2-small.json
```

역순도 같은 환경에서 다음처럼 실행한다.

```bash
PATH=/opt/homebrew/opt/llvm/bin:$PATH CC=/usr/bin/clang CXX=/usr/bin/clang++ \
  OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu uv run --group benchmark python - <<'PY'
import json
from pathlib import Path
from tiny_tensor_compiler.benchmark import run_benchmark

result = run_benchmark("mlp2", "small", backends=(
    "jax_xla", "inductor", "torch_eager", "native_on", "native_off",
))
Path("docs/benchmarks/m6-refresh-2026-11-04/mlp2-small-reverse.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
PY
```

## 2026-10-28 이전 측정 기록

> 아래 측정값은 공통 노드 emitter 변경 이전의 기록이다. 현재 코드에서는 MLIR
> 구조와 시간이 달라질 수 있다. 특히 당시 `relu_add`의 native on 경로에는
> `add -> relu` fusion이 적용되지 않았다.

이 단계는 M5 fusion의 수치 의미 보존과
CPU 실행시간을 확인하는 실험이며, 더 빠른 컴파일러를 만들었다는 주장은 아니다.

## 재현

```bash
uv sync --group benchmark
PATH=/opt/homebrew/opt/llvm/bin:$PATH CC=/usr/bin/clang CXX=/usr/bin/clang++ OMP_NUM_THREADS=1 \
  uv run --group benchmark python -m tiny_tensor_compiler.benchmark \
  --workload mlp2 --size small --output docs/benchmarks/m6-mlp2-small.json
```

macOS 실험 머신에서는 Homebrew LLVM 23.1.1의 `mlir-opt`·`llc`·`clang`을 사용했고,
PyTorch Inductor의 C++ 생성에는 시스템 `clang++`를 지정했다. Homebrew `clang++`로는
설치된 PyTorch 2.14.1의 헤더 컴파일에서 `unknown type name 'uint'` 오류가 났다.
다른 머신에서는 도구를 `PATH`에 놓고 사용할 C++ 컴파일러를 환경에 맞게 지정한다.

`--workload`는 `relu_add`, `matmul`, `mlp2`; `--size`는 `small`, `medium`, `large`다.
기본 seed는 7, 워밍업은 5회, 반복 표본은 30개다. 짧은 호출은 파일의 `batch_size`만큼
묶어서 잰 뒤 호출당 시간으로 환산한다. JSON에는 묶음 전체 시간과 호출당 원시 표본을
모두 저장한다. `-reverse.json` 파일은 실행 대상 순서를 뒤집은 두 번째 측정이다.

## 정확성

18개 결과 파일의 90개 실행 결과가 모두 기준 계산과 허용 오차 내에서 일치했다. 기본 기준은
`atol=1e-5`, `rtol=1e-4`다. 큰 2층 MLP는 긴 float32 누적합 때문에 NumPy 기준과
native/Inductor의 최대 절대 차이가 약 `1.07e-4`였다. float64 기준과도 각 실행기의
차이가 비슷한 규모였으므로 이 사례에만 **모든 실행기에 같은** `atol=1.5e-4`를
적용했다. 기존 기준에서 실패한 결과는 당시 성능 표본에 넣지 않고 다시 측정했다.

## 반복 실행 시간

단위는 µs/호출이다. 각 칸의 `앞/뒤`는 기본 순서와 역순 측정의 중앙값이다.

| 워크로드 | 크기 | 자체 off | 자체 on | PyTorch eager | Inductor | JAX/XLA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| relu_add | small | 8.1/8.5 | 2.4/10.0 | 1.5/1.5 | 14.0/13.9 | 4.3/4.2 |
| relu_add | medium | 11.0/9.1 | 4.0/4.1 | 1.8/1.8 | 14.4/15.0 | 4.7/4.9 |
| relu_add | large | 28.4/9.9 | 28.7/12.0 | 5.0/5.1 | 16.6/16.8 | 9.9/9.8 |
| matmul | small | 9.1/2.6 | 2.7/8.4 | 0.9/1.0 | 14.7/16.8 | 4.3/4.5 |
| matmul | medium | 133.0/65.6 | 134.0/55.1 | 1.6/1.6 | 17.2/17.6 | 16.7/16.6 |
| matmul | large | 1185.6/1721.2 | 1725.0/1390.6 | 5.2/5.4 | 20.7/21.6 | 76.9/78.6 |
| mlp2 | small | 13.2/3.3 | 10.7/5.3 | 4.3/4.2 | 19.4/19.4 | 5.6/5.9 |
| mlp2 | medium | 202.8/203.8 | 197.2/95.6 | 6.5/6.6 | 23.3/23.3 | 30.5/34.1 |
| mlp2 | large | 2406.7/2408.1 | 2415.4/2463.6 | 21.0/21.5 | 36.4/36.1 | 125.7/126.3 |

이 측정 당시 M5의 `add -> relu` fusion은 `mlp2`의 일반 버퍼 파이프라인에서만 적용됐다.
`relu_add`와 단독 `matmul`의 off/on 차이를 fusion 효과로 읽으면 안 된다.
`mlp2`에서도 off/on 측정 순서에 따른 변동이 있어 **안정적인 속도 향상은 확인되지 않았다.**
다섯 대상의 절대 시간 차이 역시 이 작은 CPU 워크로드와 호출 경계에서 관찰한 값이다.

## 최초 사용 시간

단위는 ms다. 아래 표는 기본 순서 측정이며, 입력 변환과 import는 제외했다.
자체 실행기는 MLIR/LLVM 변환·object 생성·링크·첫 호출을 포함하고,
Inductor/JAX는 첫 호출에서 일어나는 컴파일과 결과 완료를 포함한다.

| 워크로드 | 크기 | 자체 off | 자체 on | PyTorch eager | Inductor | JAX/XLA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| relu_add | small | 534.7 | 850.6 | 0.1 | 2596.9 | 29.8 |
| relu_add | medium | 540.6 | 518.1 | 0.1 | 1703.8 | 40.2 |
| relu_add | large | 533.0 | 555.9 | 0.1 | 1681.1 | 108.9 |
| matmul | small | 536.4 | 505.0 | 0.0 | 1272.0 | 23.6 |
| matmul | medium | 525.8 | 528.6 | 0.1 | 1309.5 | 27.6 |
| matmul | large | 538.6 | 524.9 | 0.1 | 1313.9 | 21.3 |
| mlp2 | small | 544.8 | 547.9 | 0.2 | 1866.5 | 103.4 |
| mlp2 | medium | 538.6 | 514.7 | 0.2 | 1843.1 | 46.6 |
| mlp2 | large | 534.5 | 530.8 | 0.2 | 1806.2 | 37.9 |

환경은 macOS arm64, Python 3.12.4, NumPy 2.5.3, PyTorch 2.14.1, JAX 0.11.2,
Homebrew LLVM 23.1.1이다. `OMP_NUM_THREADS=1`을 요청했지만 모든 backend의 실제
스레드 수를 독립적으로 확인하지는 않았다. 첫 사용 시간은 프로세스별로 재측정했지만
프레임워크 디스크 캐시를 완전히 격리하지 않았으므로 냉시작 시간으로 단정하지 않는다.
각 실행의 shape, 오차, 분위수, 원시 표본, 순서와 환경은 옆의 JSON 파일에 있다.
