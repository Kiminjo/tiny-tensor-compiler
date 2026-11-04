# Tiled MatMul 실험 보고서

같은 입력 행렬로 실행한 Tiled MatMul의 Graph IR 이후 산출물, 추론 결과, 시간, 자원 사용량을 기록한다. [다른 경로의 보고서](non-tiled.md)와 같은 행을 대조하면 된다.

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
    %c2 = arith.constant 2 : index
    %zero_2 = arith.constant 0.0 : f32
    scf.for %m0_2 = %c0 to %c4 step %c2 {
      %m_tile_end2 = arith.addi %m0_2, %c2 : index
      %m_end2 = arith.minsi %m_tile_end2, %c4 : index
      scf.for %n0_2 = %c0 to %c4 step %c2 {
        %n_tile_end2 = arith.addi %n0_2, %c2 : index
        %n_end2 = arith.minsi %n_tile_end2, %c4 : index
        scf.for %mi2 = %m0_2 to %m_end2 step %c1 {
          scf.for %ni2 = %n0_2 to %n_end2 step %c1 {
            memref.store %zero_2, %out[%mi2, %ni2] : memref<4x4xf32>
          }
        }
        scf.for %k0_2 = %c0 to %c4 step %c2 {
          %k_tile_end2 = arith.addi %k0_2, %c2 : index
          %k_end2 = arith.minsi %k_tile_end2, %c4 : index
          scf.for %m2 = %m0_2 to %m_end2 step %c1 {
            scf.for %n2 = %n0_2 to %n_end2 step %c1 {
              %previous2 = memref.load %out[%m2, %n2] : memref<4x4xf32>
              %sum2 = scf.for %k2 = %k0_2 to %k_end2 step %c1 iter_args(%acc2 = %previous2) -> (f32) {
                %lhs2 = memref.load %x[%m2, %k2] : memref<4x4xf32>
                %rhs2 = memref.load %w[%k2, %n2] : memref<4x4xf32>
                %product2 = arith.mulf %lhs2, %rhs2 : f32
                %next2 = arith.addf %acc2, %product2 : f32
                scf.yield %next2 : f32
              }
              memref.store %sum2, %out[%m2, %n2] : memref<4x4xf32>
            }
          }
        }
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
    %42 = llvm.mlir.constant(2 : index) : i64
    %43 = llvm.mlir.constant(0.000000e+00 : f32) : f32
    llvm.br ^bb1(%39 : i64)
  ^bb1(%44: i64):  // 2 preds: ^bb0, ^bb23
    %45 = llvm.icmp "slt" %44, %41 : i64
    llvm.cond_br %45, ^bb2, ^bb24
  ^bb2:  // pred: ^bb1
    %46 = llvm.add %44, %42 : i64
    %47 = llvm.intr.smin(%46, %41) : (i64, i64) -> i64
    llvm.br ^bb3(%39 : i64)
  ^bb3(%48: i64):  // 2 preds: ^bb2, ^bb22
    %49 = llvm.icmp "slt" %48, %41 : i64
    llvm.cond_br %49, ^bb4, ^bb23
  ^bb4:  // pred: ^bb3
    %50 = llvm.add %48, %42 : i64
    %51 = llvm.intr.smin(%50, %41) : (i64, i64) -> i64
    llvm.br ^bb5(%44 : i64)
  ^bb5(%52: i64):  // 2 preds: ^bb4, ^bb9
    %53 = llvm.icmp "slt" %52, %47 : i64
    llvm.cond_br %53, ^bb6, ^bb10
  ^bb6:  // pred: ^bb5
    llvm.br ^bb7(%48 : i64)
  ^bb7(%54: i64):  // 2 preds: ^bb6, ^bb8
    %55 = llvm.icmp "slt" %54, %51 : i64
    llvm.cond_br %55, ^bb8, ^bb9
  ^bb8:  // pred: ^bb7
    %56 = llvm.extractvalue %12[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %57 = llvm.mlir.constant(4 : index) : i64
    %58 = llvm.mul %52, %57 overflow<nsw, nuw> : i64
    %59 = llvm.add %58, %54 overflow<nsw, nuw> : i64
    %60 = llvm.getelementptr inbounds|nuw %56[%59] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %43, %60 : f32, !llvm.ptr
    %61 = llvm.add %54, %40 : i64
    llvm.br ^bb7(%61 : i64)
  ^bb9:  // pred: ^bb7
    %62 = llvm.add %52, %40 : i64
    llvm.br ^bb5(%62 : i64)
  ^bb10:  // pred: ^bb5
    llvm.br ^bb11(%39 : i64)
  ^bb11(%63: i64):  // 2 preds: ^bb10, ^bb21
    %64 = llvm.icmp "slt" %63, %41 : i64
    llvm.cond_br %64, ^bb12, ^bb22
  ^bb12:  // pred: ^bb11
    %65 = llvm.add %63, %42 : i64
    %66 = llvm.intr.smin(%65, %41) : (i64, i64) -> i64
    llvm.br ^bb13(%44 : i64)
  ^bb13(%67: i64):  // 2 preds: ^bb12, ^bb20
    %68 = llvm.icmp "slt" %67, %47 : i64
    llvm.cond_br %68, ^bb14, ^bb21
  ^bb14:  // pred: ^bb13
    llvm.br ^bb15(%48 : i64)
  ^bb15(%69: i64):  // 2 preds: ^bb14, ^bb19
    %70 = llvm.icmp "slt" %69, %51 : i64
    llvm.cond_br %70, ^bb16, ^bb20
  ^bb16:  // pred: ^bb15
    %71 = llvm.extractvalue %12[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %72 = llvm.mlir.constant(4 : index) : i64
    %73 = llvm.mul %67, %72 overflow<nsw, nuw> : i64
    %74 = llvm.add %73, %69 overflow<nsw, nuw> : i64
    %75 = llvm.getelementptr inbounds|nuw %71[%74] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %76 = llvm.load %75 : !llvm.ptr -> f32
    llvm.br ^bb17(%63, %76 : i64, f32)
  ^bb17(%77: i64, %78: f32):  // 2 preds: ^bb16, ^bb18
    %79 = llvm.icmp "slt" %77, %66 : i64
    llvm.cond_br %79, ^bb18, ^bb19
  ^bb18:  // pred: ^bb17
    %80 = llvm.extractvalue %38[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %81 = llvm.mlir.constant(4 : index) : i64
    %82 = llvm.mul %67, %81 overflow<nsw, nuw> : i64
    %83 = llvm.add %82, %77 overflow<nsw, nuw> : i64
    %84 = llvm.getelementptr inbounds|nuw %80[%83] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %85 = llvm.load %84 : !llvm.ptr -> f32
    %86 = llvm.extractvalue %25[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %87 = llvm.mlir.constant(4 : index) : i64
    %88 = llvm.mul %77, %87 overflow<nsw, nuw> : i64
    %89 = llvm.add %88, %69 overflow<nsw, nuw> : i64
    %90 = llvm.getelementptr inbounds|nuw %86[%89] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %91 = llvm.load %90 : !llvm.ptr -> f32
    %92 = llvm.fmul %85, %91 : f32
    %93 = llvm.fadd %78, %92 : f32
    %94 = llvm.add %77, %40 : i64
    llvm.br ^bb17(%94, %93 : i64, f32)
  ^bb19:  // pred: ^bb17
    %95 = llvm.extractvalue %12[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %96 = llvm.mlir.constant(4 : index) : i64
    %97 = llvm.mul %67, %96 overflow<nsw, nuw> : i64
    %98 = llvm.add %97, %69 overflow<nsw, nuw> : i64
    %99 = llvm.getelementptr inbounds|nuw %95[%98] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %78, %99 : f32, !llvm.ptr
    %100 = llvm.add %69, %40 : i64
    llvm.br ^bb15(%100 : i64)
  ^bb20:  // pred: ^bb15
    %101 = llvm.add %67, %40 : i64
    llvm.br ^bb13(%101 : i64)
  ^bb21:  // pred: ^bb13
    %102 = llvm.add %63, %42 : i64
    llvm.br ^bb11(%102 : i64)
  ^bb22:  // pred: ^bb11
    %103 = llvm.add %48, %42 : i64
    llvm.br ^bb3(%103 : i64)
  ^bb23:  // pred: ^bb3
    %104 = llvm.add %44, %42 : i64
    llvm.br ^bb1(%104 : i64)
  ^bb24:  // pred: ^bb1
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

25:                                               ; preds = %102, %3
  %26 = phi i64 [ %103, %102 ], [ 0, %3 ]
  %27 = icmp slt i64 %26, 4
  br i1 %27, label %28, label %104

28:                                               ; preds = %25
  %29 = add i64 %26, 2
  %30 = call i64 @llvm.smin.i64(i64 %29, i64 4)
  br label %31

31:                                               ; preds = %100, %28
  %32 = phi i64 [ %101, %100 ], [ 0, %28 ]
  %33 = icmp slt i64 %32, 4
  br i1 %33, label %34, label %102

34:                                               ; preds = %31
  %35 = add i64 %32, 2
  %36 = call i64 @llvm.smin.i64(i64 %35, i64 4)
  br label %37

37:                                               ; preds = %50, %34
  %38 = phi i64 [ %51, %50 ], [ %26, %34 ]
  %39 = icmp slt i64 %38, %30
  br i1 %39, label %40, label %52

40:                                               ; preds = %37
  br label %41

41:                                               ; preds = %44, %40
  %42 = phi i64 [ %49, %44 ], [ %32, %40 ]
  %43 = icmp slt i64 %42, %36
  br i1 %43, label %44, label %50

44:                                               ; preds = %41
  %45 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 1
  %46 = mul nuw nsw i64 %38, 4
  %47 = add nuw nsw i64 %46, %42
  %48 = getelementptr inbounds nuw float, ptr %45, i64 %47
  store float 0.000000e+00, ptr %48, align 4
  %49 = add i64 %42, 1
  br label %41

50:                                               ; preds = %41
  %51 = add i64 %38, 1
  br label %37

52:                                               ; preds = %37
  br label %53

53:                                               ; preds = %98, %52
  %54 = phi i64 [ %99, %98 ], [ 0, %52 ]
  %55 = icmp slt i64 %54, 4
  br i1 %55, label %56, label %100

56:                                               ; preds = %53
  %57 = add i64 %54, 2
  %58 = call i64 @llvm.smin.i64(i64 %57, i64 4)
  br label %59

59:                                               ; preds = %96, %56
  %60 = phi i64 [ %97, %96 ], [ %26, %56 ]
  %61 = icmp slt i64 %60, %30
  br i1 %61, label %62, label %98

62:                                               ; preds = %59
  br label %63

63:                                               ; preds = %90, %62
  %64 = phi i64 [ %95, %90 ], [ %32, %62 ]
  %65 = icmp slt i64 %64, %36
  br i1 %65, label %66, label %96

66:                                               ; preds = %63
  %67 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 1
  %68 = mul nuw nsw i64 %60, 4
  %69 = add nuw nsw i64 %68, %64
  %70 = getelementptr inbounds nuw float, ptr %67, i64 %69
  %71 = load float, ptr %70, align 4
  br label %72

72:                                               ; preds = %76, %66
  %73 = phi i64 [ %89, %76 ], [ %54, %66 ]
  %74 = phi float [ %88, %76 ], [ %71, %66 ]
  %75 = icmp slt i64 %73, %58
  br i1 %75, label %76, label %90

76:                                               ; preds = %72
  %77 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %24, 1
  %78 = mul nuw nsw i64 %60, 4
  %79 = add nuw nsw i64 %78, %73
  %80 = getelementptr inbounds nuw float, ptr %77, i64 %79
  %81 = load float, ptr %80, align 4
  %82 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %17, 1
  %83 = mul nuw nsw i64 %73, 4
  %84 = add nuw nsw i64 %83, %64
  %85 = getelementptr inbounds nuw float, ptr %82, i64 %84
  %86 = load float, ptr %85, align 4
  %87 = fmul float %81, %86
  %88 = fadd float %74, %87
  %89 = add i64 %73, 1
  br label %72

90:                                               ; preds = %72
  %91 = extractvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } %10, 1
  %92 = mul nuw nsw i64 %60, 4
  %93 = add nuw nsw i64 %92, %64
  %94 = getelementptr inbounds nuw float, ptr %91, i64 %93
  store float %74, ptr %94, align 4
  %95 = add i64 %64, 1
  br label %63

96:                                               ; preds = %63
  %97 = add i64 %60, 1
  br label %59

98:                                               ; preds = %59
  %99 = add i64 %54, 2
  br label %53

100:                                              ; preds = %53
  %101 = add i64 %32, 2
  br label %31

102:                                              ; preds = %31
  %103 = add i64 %26, 2
  br label %25

104:                                              ; preds = %25
  ret void
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smin.i64(i64, i64) #0

attributes #0 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
```

원본 MLIR에는 출력 블록 초기화, `k0` 블록 루프, 이전 부분 합 `memref.load`, 갱신된 부분 합 `memref.store`가 드러난다. 변환된 MLIR의 `llvm.intr.smin`은 마지막 타일의 경계를 자르며, LLVM IR에서는 `@llvm.smin.i64` 호출로 나타난다. LLVM IR의 출력 주소에 대한 `load float`는 K 블록 사이에 보관한 부분 합을 다시 읽는 단계다. A/B 블록을 별도의 로컬 버퍼로 복사하는 명령은 없다.

## 중간 산출물 크기

아래 byte는 실제 저장된 파일의 크기다. 공유 라이브러리 크기는 링크 메타데이터의 영향을 받는다.

| 사례 | 원본 MLIR | 변환 MLIR | LLVM IR | object | 공유 라이브러리 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4x4x4 | 1650 | 7878 | 6401 | 872 | 16784 |
| 32x48x64 | 1756 | 7992 | 6427 | 896 | 16784 |
| 33x47x65 | 1756 | 7992 | 6427 | 912 | 16784 |
| 96x128x160 | 1774 | 8006 | 6443 | 904 | 16784 |

4×4 사례의 정적 IR 명령 수. 이는 파일에 적힌 명령 개수이며 **실행 중 반복되는 횟수는 아니다**.

| 원본 MLIR `scf.for` | 원본 `memref.load/store` | LLVM IR `phi` | LLVM IR `load/store` |
| ---: | ---: | ---: | ---: |
| 8 | 3 / 2 | 9 | 3 / 2 |

## 추론 시간

단위: µs/호출. 괄호 안은 측정 표본의 25~75 백분위 구간. 기본·역순은 두 경로의 실행 순서다.

| 사례 | 순서 | 할당 포함 중앙값 (P25~P75) | 사전 할당 중앙값 | 첫 호출 | 배치 크기 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4x4x4 | 기본 | 7.21 (3.46~8.28) | 1.30 | 62.50 | 235 |
| 4x4x4 | 역순 | 11.14 (9.04~13.90) | 1.29 | 86.29 | 108 |
| 32x48x64 | 기본 | 168.38 (138.34~212.14) | 75.95 | 564.96 | 7 |
| 32x48x64 | 역순 | 162.44 (129.65~210.41) | 67.36 | 377.75 | 10 |
| 33x47x65 | 기본 | 178.96 (167.51~222.85) | 79.52 | 199.54 | 7 |
| 33x47x65 | 역순 | 180.22 (167.79~215.38) | 79.52 | 257.21 | 8 |
| 96x128x160 | 기본 | 1699.06 (1499.03~2014.71) | 840.46 | 5273.79 | 1 |
| 96x128x160 | 역순 | 1850.98 (1622.09~2099.29) | 1338.32 | 2739.92 | 1 |

`첫 호출`은 컴파일이 끝난 뒤의 첫 native 호출이다. 할당 포함과 사전 할당 측정은 연속 수행되므로 CPU 주파수·캐시·시스템 부하의 영향을 받을 수 있다.

## 컴파일 시간

단위: ms. 각 값은 개별 실행의 벽시계 시간이며, 도구 첫 실행이나 시스템 상태의 영향을 받는다.

| 사례 | 순서 | MLIR 생성 | 검증 | MLIR → LLVM IR | object·링크 | 합계 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4x4x4 | 기본 | 0.04 | 18.47 | 37.89 | 99.26 | 155.66 |
| 4x4x4 | 역순 | 0.04 | 17.33 | 34.49 | 95.58 | 147.43 |
| 32x48x64 | 기본 | 0.04 | 17.36 | 35.12 | 94.98 | 147.50 |
| 32x48x64 | 역순 | 0.04 | 17.18 | 33.51 | 93.13 | 143.86 |
| 33x47x65 | 기본 | 0.04 | 16.79 | 33.28 | 92.07 | 142.18 |
| 33x47x65 | 역순 | 0.04 | 16.84 | 33.97 | 91.67 | 142.52 |
| 96x128x160 | 기본 | 0.04 | 28.90 | 38.83 | 104.15 | 171.92 |
| 96x128x160 | 역순 | 0.04 | 17.22 | 35.10 | 94.97 | 147.33 |

## 사용 리소스

RSS 단위: MiB. CPU 시간 단위: 초. Python 최고 RSS에는 NumPy·ctypes·런타임이 포함된다. 컴파일러 자식 최고 RSS는 여러 자식의 합계가 아닌 가장 높은 관찰치다.

| 사례 | 순서 | Python 최고 RSS | 컴파일러 자식 최고 RSS | Python user/system CPU | 자식 user/system CPU |
| --- | --- | ---: | ---: | ---: | ---: |
| 4x4x4 | 기본 | 37.78 | 43.42 | 0.148 / 0.028 | 0.112 / 0.043 |
| 4x4x4 | 역순 | 37.75 | 43.34 | 0.143 / 0.025 | 0.118 / 0.041 |
| 32x48x64 | 기본 | 38.09 | 43.30 | 0.151 / 0.027 | 0.112 / 0.040 |
| 32x48x64 | 역순 | 38.11 | 43.53 | 0.155 / 0.024 | 0.117 / 0.040 |
| 33x47x65 | 기본 | 37.78 | 43.62 | 0.159 / 0.027 | 0.122 / 0.039 |
| 33x47x65 | 역순 | 37.84 | 43.50 | 0.153 / 0.024 | 0.113 / 0.040 |
| 96x128x160 | 기본 | 38.72 | 43.31 | 0.218 / 0.031 | 0.122 / 0.048 |
| 96x128x160 | 역순 | 38.44 | 43.77 | 0.214 / 0.028 | 0.115 / 0.042 |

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

Tiled 경로는 K 블록마다 출력의 이전 부분 합을 읽고 갱신해 저장한다. 따라서 4×4의 원본 MLIR은 1,650 bytes, LLVM IR은 6,401 bytes로 일반 경로보다 크다. 출력 블록 초기화와 경계 검사도 추가된다.

33×47×65는 타일 16으로 나누어떨어지지 않는다. `arith.minsi`/`llvm.smin`이 마지막 M/N/K 블록의 상한을 자르며, 결과는 일반 경로와 비트 단위로 일치했다.

4×4 및 32×48×64의 할당 포함 중앙값은 실행 순서에 따라 우열이 달라진다. 96×128×160에서도 Tiled의 사전 할당 중앙값은 기본/역순 840/1,338 µs로 크게 흔들렸다. 현재 결과만으로 타일링의 일관된 속도 이득을 주장할 수 없다.

명시적인 A/B 타일 복사, 벡터화, 캐시 계측은 없다. RSS는 프로세스 전체 최고치여서 부분 합의 추가 메모리 접근량을 직접 측정하지 못한다.
