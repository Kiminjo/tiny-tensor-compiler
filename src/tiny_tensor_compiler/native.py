"""LLVM IR을 네이티브 공유 라이브러리로 빌드하는 단계.

큰 그림에서 이 파일은 다음 위치에 있다.

Python tensor graph -> MLIR text -> LLVM IR -> native shared library -> ctypes 호출

여기서는 LLVM IR 텍스트를 받아 `llc`로 object 파일을 만들고, `clang`으로
공유 라이브러리를 링크한다. ELI5로 말하면 "요리법 문서(LLVM IR)"를
"주방장이 바로 실행할 수 있는 완성된 조리 도구(동적 라이브러리)"로 바꾸는
단계다.
"""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path

from tiny_tensor_compiler.toolchain import Toolchain


def shared_library_suffix() -> str:
    """현재 운영체제에서 자연스러운 공유 라이브러리 확장자를 고른다.

    Linux에서는 보통 `.so`, macOS에서는 보통 `.dylib`를 쓴다. 사용자가 말한
    `.so`는 "공유 라이브러리"를 가리키는 일반 표현으로 이해하면 된다.
    """

    if platform.system() == "Darwin":
        return ".dylib"
    if platform.system() == "Windows":
        return ".dll"
    return ".so"


def build_shared_library_from_llvm_ir(
    llvm_ir: str,
    output_dir: Path,
    module_name: str = "module",
    toolchain: Toolchain | None = None,
) -> Path:
    """LLVM IR 텍스트를 object 파일로 컴파일한 뒤 공유 라이브러리로 링크한다."""

    tools = (toolchain or Toolchain.from_path()).require_native_tools()
    output_dir.mkdir(parents=True, exist_ok=True)

    llvm_ir_path = output_dir / f"{module_name}.ll"
    object_path = output_dir / f"{module_name}.o"
    library_path = output_dir / f"lib{module_name}{shared_library_suffix()}"

    # 디버깅을 쉽게 하기 위해 LLVM IR도 파일로 남긴다. 실패했을 때 이 파일을
    # `llc`에 직접 넣어보면 어느 단계에서 깨졌는지 빠르게 확인할 수 있다.
    llvm_ir_path.write_text(llvm_ir, encoding="utf-8")

    # 1단계: LLVM IR(.ll)을 object 파일(.o)로 컴파일한다.
    _run_command([tools.llc, "-filetype=obj", str(llvm_ir_path), "-o", str(object_path)])

    # 2단계: object 파일을 Python `ctypes`가 로드할 수 있는 공유 라이브러리로 링크한다.
    _run_command([tools.clang, "-shared", str(object_path), "-o", str(library_path)])

    return library_path


def _run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    """외부 빌드 명령을 실행하고 실패 시 stderr를 보존한 예외를 발생시킨다."""

    return subprocess.run(
        args,
        text=True,
        capture_output=True,
        check=True,
    )
