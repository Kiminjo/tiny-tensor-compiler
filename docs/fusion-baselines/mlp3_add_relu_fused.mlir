module {
  func.func @mlp3_fused(%x: memref<2x3xf32>, %w1: memref<3x4xf32>, %b1: memref<4xf32>, %w2: memref<4x3xf32>, %b2: memref<3xf32>, %w3: memref<3x2xf32>, %b3: memref<2xf32>, %out: memref<2x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %temp7 = memref.alloc() : memref<2x4xf32>
    %temp9 = memref.alloc() : memref<2x4xf32>
    %temp10 = memref.alloc() : memref<2x3xf32>
    %temp12 = memref.alloc() : memref<2x3xf32>
    %temp13 = memref.alloc() : memref<2x2xf32>
    %zero_7 = arith.constant 0.0 : f32
    scf.for %m7 = %c0 to %c2 step %c1 {
      scf.for %n7 = %c0 to %c4 step %c1 {
        %sum7 = scf.for %k7 = %c0 to %c3 step %c1 iter_args(%acc7 = %zero_7) -> (f32) {
          %lhs7 = memref.load %x[%m7, %k7] : memref<2x3xf32>
          %rhs7 = memref.load %w1[%k7, %n7] : memref<3x4xf32>
          %product7 = arith.mulf %lhs7, %rhs7 : f32
          %next7 = arith.addf %acc7, %product7 : f32
          scf.yield %next7 : f32
        }
        memref.store %sum7, %temp7[%m7, %n7] : memref<2x4xf32>
      }
    }
    scf.for %i9_0 = %c0 to %c2 step %c1 {
      scf.for %i9_1 = %c0 to %c4 step %c1 {
        %lhs9 = memref.load %temp7[%i9_0, %i9_1] : memref<2x4xf32>
        %rhs9 = memref.load %b1[%i9_1] : memref<4xf32>
        %biased9 = arith.addf %lhs9, %rhs9 : f32
        %zero_relu9 = arith.constant 0.0 : f32
        %is_negative9 = arith.cmpf olt, %biased9, %zero_relu9 : f32
        %relu9 = arith.select %is_negative9, %zero_relu9, %biased9 : f32
        memref.store %relu9, %temp9[%i9_0, %i9_1] : memref<2x4xf32>
      }
    }
    %zero_10 = arith.constant 0.0 : f32
    scf.for %m10 = %c0 to %c2 step %c1 {
      scf.for %n10 = %c0 to %c3 step %c1 {
        %sum10 = scf.for %k10 = %c0 to %c4 step %c1 iter_args(%acc10 = %zero_10) -> (f32) {
          %lhs10 = memref.load %temp9[%m10, %k10] : memref<2x4xf32>
          %rhs10 = memref.load %w2[%k10, %n10] : memref<4x3xf32>
          %product10 = arith.mulf %lhs10, %rhs10 : f32
          %next10 = arith.addf %acc10, %product10 : f32
          scf.yield %next10 : f32
        }
        memref.store %sum10, %temp10[%m10, %n10] : memref<2x3xf32>
      }
    }
    scf.for %i12_0 = %c0 to %c2 step %c1 {
      scf.for %i12_1 = %c0 to %c3 step %c1 {
        %lhs12 = memref.load %temp10[%i12_0, %i12_1] : memref<2x3xf32>
        %rhs12 = memref.load %b2[%i12_1] : memref<3xf32>
        %biased12 = arith.addf %lhs12, %rhs12 : f32
        %zero_relu12 = arith.constant 0.0 : f32
        %is_negative12 = arith.cmpf olt, %biased12, %zero_relu12 : f32
        %relu12 = arith.select %is_negative12, %zero_relu12, %biased12 : f32
        memref.store %relu12, %temp12[%i12_0, %i12_1] : memref<2x3xf32>
      }
    }
    %zero_13 = arith.constant 0.0 : f32
    scf.for %m13 = %c0 to %c2 step %c1 {
      scf.for %n13 = %c0 to %c2 step %c1 {
        %sum13 = scf.for %k13 = %c0 to %c3 step %c1 iter_args(%acc13 = %zero_13) -> (f32) {
          %lhs13 = memref.load %temp12[%m13, %k13] : memref<2x3xf32>
          %rhs13 = memref.load %w3[%k13, %n13] : memref<3x2xf32>
          %product13 = arith.mulf %lhs13, %rhs13 : f32
          %next13 = arith.addf %acc13, %product13 : f32
          scf.yield %next13 : f32
        }
        memref.store %sum13, %temp13[%m13, %n13] : memref<2x2xf32>
      }
    }
    scf.for %i14_0 = %c0 to %c2 step %c1 {
      scf.for %i14_1 = %c0 to %c2 step %c1 {
        %lhs14 = memref.load %temp13[%i14_0, %i14_1] : memref<2x2xf32>
        %rhs14 = memref.load %b3[%i14_1] : memref<2xf32>
        %biased14 = arith.addf %lhs14, %rhs14 : f32
        memref.store %biased14, %out[%i14_0, %i14_1] : memref<2x2xf32>
      }
    }
    memref.dealloc %temp13 : memref<2x2xf32>
    memref.dealloc %temp12 : memref<2x3xf32>
    memref.dealloc %temp10 : memref<2x3xf32>
    memref.dealloc %temp9 : memref<2x4xf32>
    memref.dealloc %temp7 : memref<2x4xf32>
    return
  }
}
