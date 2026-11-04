"""외부 MLIR/LLVM CLI 도구를 Python에서 호출하기 위한 얇은 래퍼.

이 프로젝트는 교육 목적상 MLIR Python 바인딩을 바로 쓰지 않고,
MLIR 텍스트를 만든 뒤 `mlir-opt`, `mlir-translate` 같은 CLI에 넘기는
방식을 먼저 사용한다. 이렇게 하면 중간 산출물인 MLIR 텍스트를 직접
눈으로 확인할 수 있어서 디버깅이 쉽다.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Toolchain:
    """텍스트 기반 MLIR/LLVM 파이프라인에서 사용할 실행 파일 경로 모음."""

    mlir_opt: str
    mlir_translate: str
    llc: str | None = None
    clang: str | None = None

    @classmethod
    def from_path(cls) -> Toolchain:
        """현재 PATH에서 필요한 CLI 도구를 찾는다.

        `mlir-opt`와 `mlir-translate`는 MLIR 텍스트 파이프라인의 필수 도구라
        없으면 바로 에러를 낸다. `llc`와 `clang`은 네이티브 실행 단계에서
        필요하므로 지금은 선택값으로 둔다.
        """
        return cls(
            mlir_opt=_require_executable("mlir-opt"),
            mlir_translate=_require_executable("mlir-translate"),
            llc=shutil.which("llc"),
            clang=shutil.which("clang"),
        )

    def require_native_tools(self) -> Toolchain:
        """네이티브 실행 단계에 필요한 `llc`와 `clang`이 있는지 확인한다.

        MLIR을 LLVM IR까지 낮추는 것과, LLVM IR을 실제 CPU가 실행할 수 있는
        동적 라이브러리로 만드는 것은 서로 다른 단계다. 이 메서드는 두 번째
        단계에 필요한 도구가 빠져 있을 때 일찍 실패하게 만든다.
        """

        if self.llc is None:
            raise FileNotFoundError(
                "Required executable 'llc' was not found on PATH. "
                "Install LLVM tools and retry."
            )
        if self.clang is None:
            raise FileNotFoundError(
                "Required executable 'clang' was not found on PATH. "
                "Install Clang and retry."
            )
        return self


def verify_mlir_text(mlir_text: str, toolchain: Toolchain | None = None) -> str:
    """MLIR 텍스트가 문법/검증 규칙을 통과하는지 `mlir-opt`로 확인한다."""

    tools = toolchain or Toolchain.from_path()
    result = _run_text_pipeline([tools.mlir_opt, "--verify-diagnostics"], mlir_text)
    return result.stdout


def lower_mlir_to_llvm_ir(
    mlir_text: str,
    toolchain: Toolchain | None = None,
    *,
    lowered_mlir_path: Path | None = None,
) -> str:
    """MLIR 텍스트를 LLVM IR 텍스트로 낮춘다.

    ELI5로 말하면, 이 함수는 "사람이 읽기 쉬운 MLIR 작업 지시서"를
    "LLVM이 더 직접적으로 이해하는 작업 지시서"로 번역한다.
    """

    tools = toolchain or Toolchain.from_path()

    # 1단계: MLIR 안의 고수준 dialect를 LLVM에 더 가까운 dialect로 변환한다.
    # 여기서는 scf/arith/memref/func/cf 같은 기본 dialect를 LLVM dialect 쪽으로 낮춘다.
    optimized = _run_text_pipeline(
        [
            tools.mlir_opt,
            "--convert-scf-to-cf",
            "--convert-arith-to-llvm",
            "--finalize-memref-to-llvm",
            # memref 인자를 descriptor 구조체 대신 포인터 하나로 받는다. ctypes 호출이 단순해짐
            "--convert-func-to-llvm=use-bare-ptr-memref-call-conv=1",
            "--convert-cf-to-llvm",
            "--reconcile-unrealized-casts",
        ],
        mlir_text,
    )
    if lowered_mlir_path is not None:
        # 실험에서 두 변형의 LLVM dialect MLIR을 보되, 실제 변환 pass를 중복 실행하지 않는다.
        lowered_mlir_path.write_text(optimized.stdout, encoding="utf-8")

    # 2단계: LLVM dialect로 낮춰진 MLIR을 실제 LLVM IR 텍스트로 번역한다.
    translated = _run_text_pipeline(
        [tools.mlir_translate, "--mlir-to-llvmir"],
        optimized.stdout,
    )
    return translated.stdout


def _run_text_pipeline(args: Sequence[str], stdin: str) -> subprocess.CompletedProcess[str]:
    """문자열 입력을 CLI 표준 입력으로 넘기고, 결과 텍스트를 받아온다.

    `check=True`를 사용하므로 CLI가 실패하면 조용히 넘어가지 않고 예외가 난다.
    컴파일러 파이프라인에서는 실패 지점을 빨리 드러내는 편이 디버깅에 유리하다.
    """
    return subprocess.run(
        list(args),
        input=stdin,
        text=True,
        capture_output=True,
        check=True,
    )


def _require_executable(name: str) -> str:
    """PATH에서 실행 파일을 찾고, 없으면 설치 안내가 담긴 에러를 낸다."""

    executable = shutil.which(name)
    if executable is None:
        raise FileNotFoundError(
            f"Required executable '{name}' was not found on PATH. "
            "Install LLVM/MLIR CLI tools and retry."
        )
    return str(Path(executable))
