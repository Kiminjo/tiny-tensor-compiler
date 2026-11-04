# 일반 MatMul 실험 보고서

같은 입력 행렬로 실행한 일반 MatMul의 Graph IR 이후 산출물, 추론 결과, 시간, 자원 사용량을 기록한다. [다른 경로의 보고서](tiled.md)와 같은 행을 대조하면 된다.

## 실험 조건

- 실행일: 2026-10-28. macOS 26.5.1, Apple M1 arm64, Python 3.12.4, Homebrew LLVM/MLIR/Clang 23.1.1.
- 단독 MatMul `C = A @ B`. `float32` C-contiguous 난수 입력, NumPy seed 7, `OMP_NUM_THREADS=1`.
- 각 변형을 별도 Python 프로세스에서 실행. 모든 대응 쌍의 입력 SHA-256 일치.
- 사례마다 기본 순서(일반 → Tiled)와 역순(Tiled → 일반) 각각 실행. 매번 warmup 5회, 측정 20개 표본.
- 측정값은 호출당 중앙값. `할당 포함`은 출력 배열 생성과 ctypes 호출을 포함하고, `사전 할당`은 출력 배열 생성만 제외한다. 순수 커널 시간은 아니다.
- 컴파일 시간은 추론 시간에서 제외. `mlir-opt` 검증 → dialect 변환 → `mlir-translate` → `llc` → `clang` 순서.
- 자원 수치는 프로세스 최고 RSS와 CPU 사용 시간이다. 캐시 미스, 메모리 대역폭, 에너지 사용량은 계측하지 않았다.

| 사례 `(M,K,N)` | 타일 `(M,N,K)` | 입력 SHA-256 |
| --- | --- | --- |
| `(4, 4, 4)` | `(2, 2, 2)` | `57b80de03a8f3895d06a42b9f11b5c1753de2eb1b387149979fb2613529e6ccd` |
| `(32, 48, 64)` | `(16, 16, 16)` | `435c3184f5ab80164de0836a05b1dd4a0219319e1d097996d3e97a483c50d1c8` |
| `(33, 47, 65)` | `(16, 16, 16)` | `1e693493d47bfa1cfa39748106d7216de56394cc1c617874d781a2212f3e820c` |
| `(96, 128, 160)` | `(16, 16, 16)` | `1c56bd3f35e9e8d1acd24da3818da1d51ebebcc169544cc95ebdcb506b1ea559` |

실행 명령(각 사례에서 `--reverse`를 추가한 실행도 수행):

```bash
PATH=/opt/homebrew/opt/llvm/bin:$PATH OMP_NUM_THREADS=1 uv run python examples/benchmark/matmul_tiling.py \
  --m 33 --k 47 --n 65 --tile-m 16 --tile-n 16 --tile-k 16 \
  --repeats 20 --warmups 5 --output build/tiled-matmul/report-runs/33x47x65
```

다른 사례에는 표의 크기와 타일 값을 대입했다. 전체 원시 표본과 각 단계 파일은 로컬 `build/tiled-matmul/report-runs/<사례>/<경로>/`에 생성된다. `build/`는 생성 산출물이며, 이 문서에는 핵심 IR 전문과 측정 수치를 직접 싣는다.

## 파이프라인 산출물: 4×4 사례 전문

아래 텍스트는 `(M,K,N)=(4,4,4)` 실행에서 저장된 파일의 원문이다. 나머지 사례도 같은 제어 흐름 구조이며, 정적 차원과 타일 상수·파일 크기가 달라진다.

### Graph → 원본 MLIR (`matmul.mlir`)

```mlir
module {
  func.func @matmul(%x: memref<4x4xf32>, %w: memref<4x4xf32>, %out: memref<4x4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %zero_2 = arith.constant 0.0 : f32
    scf.for %m2 = %c0 to %c4 step %c1 {
      scf.for %n2 = %c0 to %c4 step %c1 {
        %sum2 = scf.for %k2 = %c0 to %c4 step %c1 iter_args(%acc2 = %zero_2) -> (f32) {
          %lhs2 = memref.load %x[%m2, %k2] : memref<4x4xf32>
          %rhs2 = memref.load %w[%k2, %n2] : memref<4x4xf32>
          %product2 = arith.mulf %lhs2, %rhs2 : f32
          %next2 = arith.addf %acc2, %product2 : f32
          scf.yield %next2 : f32
        }
        memref.store %sum2, %out[%m2, %n2] : memref<4x4xf32>
      }
    }
    return
  }
}
```

### MLIR dialect 변환 (`matmul.lowered.mlir`)

```mlir
module {
  llvm.func @matmul(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) {
    %0 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %1 = llvm.insertvalue %arg2, %0[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %2 = llvm.insertvalue %arg2, %1[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %3 = llvm.mlir.constant(0 : index) : i64
    %4 = llvm.insertvalue %3, %2[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %5 = llvm.mlir.constant(4 : index) : i64
    %6 = llvm.insertvalue %5, %4[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %7 = llvm.mlir.constant(4 : index) : i64
    %8 = llvm.insertvalue %7, %6[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %9 = llvm.mlir.constant(4 : index) : i64
    %10 = llvm.insertvalue %9, %8[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %11 = llvm.mlir.constant(1 : index) : i64
    %12 = llvm.insertvalue %11, %10[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %13 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %14 = llvm.insertvalue %arg1, %13[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %15 = llvm.insertvalue %arg1, %14[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %16 = llvm.mlir.constant(0 : index) : i64
    %17 = llvm.insertvalue %16, %15[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %18 = llvm.mlir.constant(4 : index) : i64
    %19 = llvm.insertvalue %18, %17[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %20 = llvm.mlir.constant(4 : index) : i64
    %21 = llvm.insertvalue %20, %19[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %22 = llvm.mlir.constant(4 : index) : i64
    %23 = llvm.insertvalue %22, %21[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %24 = llvm.mlir.constant(1 : index) : i64
    %25 = llvm.insertvalue %24, %23[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %26 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %27 = llvm.insertvalue %arg0, %26[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %28 = llvm.insertvalue %arg0, %27[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %29 = llvm.mlir.constant(0 : index) : i64
    %30 = llvm.insertvalue %29, %28[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %31 = llvm.mlir.constant(4 : index) : i64
    %32 = llvm.insertvalue %31, %30[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %33 = llvm.mlir.constant(4 : index) : i64
    %34 = llvm.insertvalue %33, %32[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %35 = llvm.mlir.constant(4 : index) : i64
    %36 = llvm.insertvalue %35, %34[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %37 = llvm.mlir.constant(1 : index) : i64
    %38 = llvm.insertvalue %37, %36[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %39 = llvm.mlir.constant(0 : index) : i64
    %40 = llvm.mlir.constant(1 : index) : i64
    %41 = llvm.mlir.constant(4 : index) : i64
    %42 = llvm.mlir.constant(0.000000e+00 : f32) : f32
    llvm.br ^bb1(%39 : i64)
  ^bb1(%43: i64):  // 2 preds: ^bb0, ^bb8
    %44 = llvm.icmp "slt" %43, %41 : i64
    llvm.cond_br %44, ^bb2, ^bb9
  ^bb2:  // pred: ^bb1
    llvm.br ^bb3(%39 : i64)
  ^bb3(%45: i64):  // 2 preds: ^bb2, ^bb7
    %46 = llvm.icmp "slt" %45, %41 : i64
    llvm.cond_br %46, ^bb4, ^bb8
  ^bb4:  // pred: ^bb3
    llvm.br ^bb5(%39, %42 : i64, f32)
  ^bb5(%47: i64, %48: f32):  // 2 preds: ^bb4, ^bb6
    %49 = llvm.icmp "slt" %47, %41 : i64
    llvm.cond_br %49, ^bb6, ^bb7
  ^bb6:  // pred: ^bb5
    %50 = llvm.extractvalue %38[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %51 = llvm.mlir.constant(4 : index) : i64
    %52 = llvm.mul %43, %51 overflow<nsw, nuw> : i64
    %53 = llvm.add %52, %47 overflow<nsw, nuw> : i64
    %54 = llvm.getelementptr inbounds|nuw %50[%53] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %55 = llvm.load %54 : !llvm.ptr -> f32
    %56 = llvm.extractvalue %25[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %57 = llvm.mlir.constant(4 : index) : i64
    %58 = llvm.mul %47, %57 overflow<nsw, nuw> : i64
    %59 = llvm.add %58, %45 overflow<nsw, nuw> : i64
    %60 = llvm.getelementptr inbounds|nuw %56[%59] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %61 = llvm.load %60 : !llvm.ptr -> f32
    %62 = llvm.fmul %55, %61 : f32
    %63 = llvm.fadd %48, %62 : f32
    %64 = llvm.add %47, %40 : i64
    llvm.br ^bb5(%64, %63 : i64, f32)
  ^bb7:  // pred: ^bb5
    %65 = llvm.extractvalue %12[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %66 = llvm.mlir.constant(4 : index) : i64
    %67 = llvm.mul %43, %66 overflow<nsw, nuw> : i64
    %68 = llvm.add %67, %45 overflow<nsw, nuw> : i64
    %69 = llvm.getelementptr inbounds|nuw %65[%68] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %48, %69 : f32, !llvm.ptr
    %70 = llvm.add %45, %40 : i64
    llvm.br ^bb3(%70 : i64)
  ^bb8:  // pred: ^bb3
    %71 = llvm.add %43, %40 : i64
    llvm.br ^bb1(%71 : i64)
  ^bb9:  // pred: ^bb1
    llvm.return
  }
}
```

### LLVM IR (`matmul.ll`)

```llvm
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

define void @matmul(ptr %0, ptr %1, ptr %2) {
  %4 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } poison, ptr %2, 0
  %5 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %4, ptr %2, 1
  %6 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %5, i64 0, 2
  %7 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %6, i64 4, 3, 0
  %8 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %7, i64 4, 4, 0
  %9 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %8, i64 4, 3, 1
  %10 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %9, i64 1, 4, 1
  %11 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } poison, ptr %1, 0
  %12 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %11, ptr %1, 1
  %13 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %12, i64 0, 2
  %14 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %13, i64 4, 3, 0
  %15 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %14, i64 4, 4, 0
  %16 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %15, i64 4, 3, 1
  %17 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %16, i64 1, 4, 1
  %18 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } poison, ptr %0, 0
  %19 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %18, ptr %0, 1
  %20 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %19, i64 0, 2
  %21 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %20, i64 4, 3, 0
  %22 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %21, i64 4, 4, 0
  %23 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %22, i64 4, 3, 1
  %24 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %23, i64 1, 4, 1
  br label %25

25:                                               ; preds = %57, %3
  %26 = phi i64 [ %58, %57 ], [ 0, %3 ]
  %27 = icmp slt i64 %26, 4
  br i1 %27, label %28, label %59

28:                                               ; preds = %25
  br label %29

29:                                               ; preds = %51, %28
  %30 = phi i64 [ %56, %51 ], [ 0, %28 ]
  %31 = icmp slt i64 %30, 4
  br i1 %31, label %32, label %57

32:                                               ; preds = %29
  br label %33

33:                                               ; preds = %37, %32
  %34 = phi i64 [ %50, %37 ], [ 0, %32 ]
  %35 = phi float [ %49, %37 ], [ 0.000000e+00, %32 ]
  %36 = icmp slt i64 %34, 4
  br i1 %36, label %37, label %51

37:                                               ; preds = %33
  %38 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %24, 1
  %39 = mul nuw nsw i64 %26, 4
  %40 = add nuw nsw i64 %39, %34
  %41 = getelementptr inbounds nuw float, ptr %38, i64 %40
  %42 = load float, ptr %41, align 4
  %43 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 1
  %44 = mul nuw nsw i64 %34, 4
  %45 = add nuw nsw i64 %44, %30
  %46 = getelementptr inbounds nuw float, ptr %43, i64 %45
  %47 = load float, ptr %46, align 4
  %48 = fmul float %42, %47
  %49 = fadd float %35, %48
  %50 = add i64 %34, 1
  br label %33

51:                                               ; preds = %33
  %52 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 1
  %53 = mul nuw nsw i64 %26, 4
  %54 = add nuw nsw i64 %53, %30
  %55 = getelementptr inbounds nuw float, ptr %52, i64 %54
  store float %35, ptr %55, align 4
  %56 = add i64 %30, 1
  br label %29

57:                                               ; preds = %29
  %58 = add i64 %26, 1
  br label %25

59:                                               ; preds = %25
  ret void
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
```

원본 MLIR의 `m → n → k` 루프는 `C[m,n]` 한 칸을 K 전체에 걸쳐 계산하고 마지막에 한 번 저장한다. 변환된 MLIR에서는 `scf.for`가 `llvm.br`/`llvm.cond_br`로 바뀌고, `memref.load`/`store`가 포인터 주소 계산과 `llvm.load`/`store`로 바뀐다. LLVM IR의 `phi float`는 K 반복을 따라 전달되는 누적값이다.

## 중간 산출물 크기

아래 byte는 실제 저장된 파일의 크기다. 공유 라이브러리 크기는 링크 메타데이터의 영향을 받는다.

| 사례 | 원본 MLIR | 변환 MLIR | LLVM IR | object | 공유 라이브러리 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4x4x4 | 772 | 5479 | 3656 | 640 | 16784 |
| 32x48x64 | 863 | 5586 | 3671 | 640 | 16784 |
| 33x47x65 | 863 | 5586 | 3671 | 640 | 16784 |
| 96x128x160 | 877 | 5598 | 3683 | 640 | 16784 |

4×4 사례의 정적 IR 명령 수. 이는 파일에 적힌 명령 개수이며 **실행 중 반복되는 횟수는 아니다**.

| 원본 MLIR `scf.for` | 원본 `memref.load/store` | LLVM IR `phi` | LLVM IR `load/store` |
| ---: | ---: | ---: | ---: |
| 3 | 2 / 1 | 4 | 2 / 1 |

## 추론 시간

단위: µs/호출. 괄호 안은 측정 표본의 25~75 백분위 구간. 기본·역순은 두 경로의 실행 순서다.

| 사례 | 순서 | 할당 포함 중앙값 (P25~P75) | 사전 할당 중앙값 | 첫 호출 | 배치 크기 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4x4x4 | 기본 | 7.74 (6.76~9.33) | 1.13 | 53.88 | 196 |
| 4x4x4 | 역순 | 6.81 (6.29~8.34) | 1.25 | 73.08 | 226 |
| 32x48x64 | 기본 | 167.10 (154.50~208.44) | 87.69 | 358.92 | 7 |
| 32x48x64 | 역순 | 61.12 (53.49~75.22) | 42.11 | 65.75 | 46 |
| 33x47x65 | 기본 | 70.03 (56.95~91.46) | 43.06 | 79.96 | 43 |
| 33x47x65 | 역순 | 188.15 (152.83~233.98) | 75.72 | 415.42 | 7 |
| 96x128x160 | 기본 | 1563.21 (1467.42~1691.88) | 1191.17 | 3164.67 | 2 |
| 96x128x160 | 역순 | 1271.82 (1249.86~1357.74) | 1340.71 | 3228.25 | 2 |

`첫 호출`은 컴파일이 끝난 뒤의 첫 native 호출이다. 할당 포함과 사전 할당 측정은 연속 수행되므로 CPU 주파수·캐시·시스템 부하의 영향을 받을 수 있다.

## 컴파일 시간

단위: ms. 각 값은 개별 실행의 벽시계 시간이며, 도구 첫 실행이나 시스템 상태의 영향을 받는다.

| 사례 | 순서 | MLIR 생성 | 검증 | MLIR → LLVM IR | object·링크 | 합계 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4x4x4 | 기본 | 0.03 | 297.92 | 92.35 | 332.38 | 722.68 |
| 4x4x4 | 역순 | 0.03 | 17.12 | 34.34 | 92.47 | 143.97 |
| 32x48x64 | 기본 | 0.03 | 19.16 | 37.17 | 104.44 | 160.80 |
| 32x48x64 | 역순 | 0.03 | 17.01 | 33.00 | 91.34 | 141.39 |
| 33x47x65 | 기본 | 0.03 | 17.03 | 33.04 | 91.29 | 141.39 |
| 33x47x65 | 역순 | 0.03 | 19.09 | 36.43 | 91.95 | 147.50 |
| 96x128x160 | 기본 | 0.03 | 18.11 | 34.51 | 91.76 | 144.41 |
| 96x128x160 | 역순 | 0.03 | 19.26 | 36.92 | 96.89 | 153.09 |

## 사용 리소스

RSS 단위: MiB. CPU 시간 단위: 초. Python 최고 RSS에는 NumPy·ctypes·런타임이 포함된다. 컴파일러 자식 최고 RSS는 여러 자식의 합계가 아닌 가장 높은 관찰치다.

| 사례 | 순서 | Python 최고 RSS | 컴파일러 자식 최고 RSS | Python user/system CPU | 자식 user/system CPU |
| --- | --- | ---: | ---: | ---: | ---: |
| 4x4x4 | 기본 | 37.61 | 43.58 | 0.151 / 0.030 | 0.115 / 0.150 |
| 4x4x4 | 역순 | 37.75 | 43.48 | 0.148 / 0.027 | 0.115 / 0.040 |
| 32x48x64 | 기본 | 38.00 | 43.27 | 0.161 / 0.027 | 0.112 / 0.043 |
| 32x48x64 | 역순 | 37.66 | 43.25 | 0.185 / 0.023 | 0.117 / 0.041 |
| 33x47x65 | 기본 | 37.75 | 43.20 | 0.187 / 0.023 | 0.111 / 0.040 |
| 33x47x65 | 역순 | 37.95 | 43.66 | 0.167 / 0.029 | 0.122 / 0.041 |
| 96x128x160 | 기본 | 38.45 | 43.45 | 0.236 / 0.026 | 0.121 / 0.041 |
| 96x128x160 | 역순 | 38.42 | 43.58 | 0.243 / 0.033 | 0.114 / 0.044 |

## 추론 결과와 정확성

모든 실행에서 `status=ok`. 기준은 같은 `float32` 입력의 NumPy `A @ B`; `atol=1e-5`, `rtol=1e-4`로 검사했다. 별도 native 재호출에서 두 경로의 모든 출력 원소가 **비트 단위로 동일**했다.

| 사례 | NumPy 대비 최대 절대 오차 | 최대 상대 오차* | 두 경로 최대 차이 | 출력 합계 (float64 누적) |
| --- | ---: | ---: | ---: | ---: |
| 4x4x4 | 1.1920929e-07 | 4.58054929e-06 | 0 | 7.411239847541 |
| 32x48x64 | 3.33786011e-06 | 0.000144562787 | 0 | 251.268438369036 |
| 33x47x65 | 5.7220459e-06 | 0.000103805702 | 0 | 24.738788824528 |
| 96x128x160 | 7.62939453e-06 | 0.059420536 | 0 | -2377.858501264825 |

*상대 오차는 `abs(actual-expected) / max(abs(expected), 1e-5)`이다. 기준값이 0에 가까우면 이 값은 커질 수 있으므로, 최대 상대 오차 하나만으로 정확성 통과 여부를 판정하지 않는다.

각 출력의 왼쪽 위 2×4 원소(표시 자릿수만 반올림):

| 사례 | 첫 번째 행 | 두 번째 행 |
| --- | --- | --- |
| 4x4x4 | `[-0.551641, -0.120463, 1.671683, 0.652612]` | `[2.381951, 0.581808, -0.080789, -0.355374]` |
| 32x48x64 | `[0.730651, 7.103637, 3.298291, 0.319544]` | `[-0.933882, -2.106309, 0.339164, 3.030868]` |
| 33x47x65 | `[1.914261, 11.79648, 4.231039, -10.635769]` | `[5.774602, -4.899781, -2.887319, -4.899563]` |
| 96x128x160 | `[12.100037, -6.03738, -7.844556, 2.110328]` | `[-0.305347, 12.093825, 18.867077, 27.270285]` |

4×4의 전체 출력:

```text
[[-0.551641, -0.120463,  1.671683,  0.652612],
 [ 2.381951,  0.581808, -0.080789, -0.355374],
 [ 1.863855,  0.319981, -0.056687,  0.032028],
 [ 1.533668,  0.254758, -0.011386, -0.704764]]
```

## 해석과 한계

일반 경로는 한 출력 원소를 K 끝까지 누적해 한 번 저장한다. 4×4의 원본 MLIR은 772 bytes, LLVM IR은 3,656 bytes다. 같은 크기의 Tiled 경로보다 정적 루프와 출력 접근 명령이 적다.

32×48×64와 33×47×65에서는 실행 순서를 뒤집었을 때 할당 포함 중앙값이 크게 바뀌었다. 이 측정만으로 일반 경로가 항상 빠르다고 결론낼 수 없다. 96×128×160에서도 기본/역순의 사전 할당 시간이 1,191/1,341 µs로 달랐다.

RSS는 프로세스 전체 최고치이므로 출력 원소에 대한 메모리 읽기·쓰기 횟수나 CPU 캐시 사용량을 직접 나타내지 않는다. 더 엄밀한 성능 원인을 확인하려면 실행 환경을 고정하고 하드웨어 카운터와 반복 실행을 추가해야 한다.
