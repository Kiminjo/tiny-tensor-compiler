module {
  func.func @linear(%x: memref<2x3xf32>, %w: memref<3x2xf32>, %b: memref<2xf32>, %out: memref<2x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %temp0 = memref.alloc() : memref<2x2xf32>
    %zero = arith.constant 0.0 : f32
    scf.for %m = %c0 to %c2 step %c1 {
      scf.for %n = %c0 to %c2 step %c1 {
        %sum = scf.for %k = %c0 to %c3 step %c1 iter_args(%acc = %zero) -> (f32) {
          %lhs = memref.load %x[%m, %k] : memref<2x3xf32>
          %rhs = memref.load %w[%k, %n] : memref<3x2xf32>
          %product = arith.mulf %lhs, %rhs : f32
          %next = arith.addf %acc, %product : f32
          scf.yield %next : f32
        }
        memref.store %sum, %temp0[%m, %n] : memref<2x2xf32>
      }
    }
    // Fusion baseline으로 이 MLIR을 저장해 둔다. 현재 구조는 matmul 결과를
    // %temp0에 한 번 저장한 뒤, 아래의 두 번째 m/n loop에서 다시 읽어 bias를 더한다.
    // 비효율은 같은 output 영역을 두 번 순회하고, temp store/load 메모리 왕복이 생긴다는 점이다.
    // 나중에 fusion이 들어가면 이 두 loop가 하나로 합쳐지고 %temp0 alloc/store/load가 사라져야 한다.
    scf.for %m = %c0 to %c2 step %c1 {
      scf.for %n = %c0 to %c2 step %c1 {
        %matmul_value = memref.load %temp0[%m, %n] : memref<2x2xf32>
        %bias_value = memref.load %b[%n] : memref<2xf32>
        %biased = arith.addf %matmul_value, %bias_value : f32
        memref.store %biased, %out[%m, %n] : memref<2x2xf32>
      }
    }
    memref.dealloc %temp0 : memref<2x2xf32>
    return
  }
}
