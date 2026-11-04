# M6 CPU 벤치마크

> 아래 측정값은 2026-10-28 공통 노드 emitter 변경 이전의 기록이다. 현재 코드에서
> 다시 실행하면 MLIR 구조와 시간이 달라질 수 있다. 특히 `relu_add`의 native on
> 경로에도 이제 `add -> relu` fusion이 적용된다.

쉽게 말하면, **같은 문제를 다섯 실행기에 풀게 하고 답을 먼저 채점한 다음 시간을 잰다.**
답이 틀리면 시간 표본을 기록하지 않는다. 이 단계는 M5 fusion의 수치 의미 보존과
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
