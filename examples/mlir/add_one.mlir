// `x + 1`을 손으로 쓴 MLIR. emitter가 나중에 자동 생성할 목표 형태
// x: 입력 버퍼, out: 결과 버퍼. 반복 범위 3은 trace 때 선언한 shape (3,)
module {
  func.func @add_one(%x: memref<3xf32>, %out: memref<3xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %one = arith.constant 1.0 : f32
    // for i in range(0, 3): out[i] = x[i] + 1
    scf.for %i = %c0 to %c3 step %c1 {
      %v = memref.load %x[%i] : memref<3xf32>
      %r = arith.addf %v, %one : f32
      memref.store %r, %out[%i] : memref<3xf32>
    }
    return
  }
}
