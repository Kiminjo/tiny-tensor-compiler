// 가장 작은 MLIR 예제: i32 상수 두 개를 더해서 반환한다.
//
// 큰 그림에서 이 파일은 "우리 컴파일러가 나중에 생성해야 할 MLIR 텍스트"의
// 아주 작은 표본이다. 아직 Tensor/Graph에서 자동 생성한 것은 아니고,
// MLIR CLI 연결이 정상인지 확인하기 위해 손으로 작성한 예제다.
module {
  func.func @add_i32() -> i32 {
    %lhs = arith.constant 2 : i32
    %rhs = arith.constant 40 : i32
    %sum = arith.addi %lhs, %rhs : i32
    return %sum : i32
  }
}
