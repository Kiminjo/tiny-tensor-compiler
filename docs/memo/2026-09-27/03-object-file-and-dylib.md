# object file과 dylib 정리

- 작성일: 2026-09-27
- 맥락: `relu_add` e2e 예제에서 `.ll`, `.o`, `.dylib` 산출물의 의미 확인

## 핵심 요약

- object file은 보통 `.o`
- macOS 동적 라이브러리는 `.dylib`
- Linux 동적 라이브러리는 `.so`
- Windows 동적 라이브러리는 `.dll`

## 현재 예제의 native build 흐름

```text
MLIR text
  -> mlir-opt / mlir-translate
LLVM IR (.ll)
  -> llc
object file (.o)
  -> clang -shared
dynamic library (.dylib / .so)
  -> Python ctypes
native 함수 호출
```

## object file의 의미

- `.o`는 최종 실행 파일이나 라이브러리가 아님
- CPU가 실행할 수 있는 기계어 조각에 가까움
- 아직 링크가 끝나지 않은 중간 산출물
- 큰 C/C++ 프로젝트에서는 여러 `.o`를 모아서 하나의 실행 파일이나 라이브러리를 만듦

```text
a.c -> a.o
b.c -> b.o
c.c -> c.o
        -> libfoo.dylib / libfoo.so
```

## Python 비유

- `.py`
  - 사람이 작성한 소스
- `.pyc`
  - 실행을 위해 생기는 중간 bytecode 캐시
- `.whl`
  - 배포용 패키지

- `.o`는 억지로 비유하면 `.pyc`에 더 가까움
- `.dylib`/`.so`는 wheel이라기보다는 운영체제와 `ctypes`가 로드할 수 있는 native binary library

## 큰 그림에서의 중요도

- AI 컴파일러 전체 구조에서는 깊게 파고들 우선순위가 낮음
- 지금은 다음 정도만 알면 충분함
  - `.ll`: LLVM IR 텍스트
  - `.o`: 링크 전 native code 조각
  - `.dylib`/`.so`: Python에서 로드 가능한 동적 라이브러리

- relocation, symbol table, linker script, ABI 세부사항은 현재 큰 그림에서 중요도가 낮음
- 다음 학습 우선순위는 MatMul lowering, 중간 버퍼, 메모리 수명
