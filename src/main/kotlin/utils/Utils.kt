package com.viplearner.utils

import kotlin.math.exp

const val DATA_PATH = "/Users/nombaadmin/Documents/neural-netwoks-and-deep-learning/src/main/kotlin/data/mnist.pkl.gz"

fun dotProduct(a: DoubleArray, b: DoubleArray): Double {
    require(a.size == b.size) { "Arrays must be of the same length" }
    return a.indices.sumOf { i -> a[i] * b[i] }
}

fun dotProduct(a: Array<DoubleArray>, b: DoubleArray): DoubleArray {
    require(a[0].size == b.size) { "Incompatible dimensions for matrix-vector multiplication" }
    return DoubleArray(a.size) { i ->
        dotProduct(a[i], b)
    }
}

fun sigmoid(z: Double): Double {
    return 1.0 / (1.0 + exp(-z))
}

fun sigmoid(z: DoubleArray): DoubleArray {
    return DoubleArray(z.size) { i -> sigmoid(z[i]) }
}

fun sigmoidPrime(z: Double): Double {
    val s = sigmoid(z)
    return s * (1.0 - s)
}

fun sigmoidPrime(z: DoubleArray): DoubleArray {
    return DoubleArray(z.size) { i -> sigmoidPrime(z[i]) }
}

fun costDerivative(outputActivations: DoubleArray, y: DoubleArray): DoubleArray {
    return DoubleArray(outputActivations.size) { i -> outputActivations[i] - y[i] }
}

fun vectorize(y: Int, size: Int): DoubleArray {
    val result = DoubleArray(size) { 0.0 }
    result[y] = 1.0
    return result
}

fun elementwiseMultiply(a: DoubleArray, b: DoubleArray): DoubleArray {
    require(a.size == b.size) { "Arrays must have the same size" }
    return DoubleArray(a.size) { i -> a[i] * b[i] }
}

fun elementwiseAddition(a: DoubleArray, b: DoubleArray): DoubleArray {
    require(a.size == b.size) { "Arrays must have the same size" }
    return DoubleArray(a.size) { i -> a[i] + b[i] }
}

fun outerProduct(a: DoubleArray, b: DoubleArray): Array<DoubleArray> {
    return Array(a.size) { i ->
        DoubleArray(b.size) { j ->
            a[i] * b[j]
        }
    }
}

fun transpose(matrix: Array<DoubleArray>): Array<DoubleArray> {
    if (matrix.isEmpty()) return emptyArray()
    return Array(matrix[0].size) { j ->
        DoubleArray(matrix.size) { i ->
            matrix[i][j]
        }
    }
}

fun matrixVectorMultiply(matrix: Array<DoubleArray>, vector: DoubleArray): DoubleArray {
    require(matrix.isNotEmpty() && matrix[0].size == vector.size) {
        "Matrix columns (${matrix[0].size}) must match vector size (${vector.size})"
    }
    return DoubleArray(matrix.size) { i ->
        matrix[i].indices.sumOf { j -> matrix[i][j] * vector[j] }
    }
}
