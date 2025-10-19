package com.viplearner

import com.viplearner.utils.MNISTDataset
import com.viplearner.utils.dotProduct
import com.viplearner.utils.sigmoid
import com.viplearner.utils.sigmoidPrime
import com.viplearner.utils.costDerivative
import com.viplearner.utils.elementwiseAddition
import com.viplearner.utils.vectorize
import com.viplearner.utils.elementwiseMultiply
import com.viplearner.utils.matrixVectorMultiply
import com.viplearner.utils.outerProduct
import com.viplearner.utils.transpose
import kotlin.random.Random
import kotlin.math.sqrt
import kotlin.math.ln
import kotlin.math.cos
import kotlin.math.PI


class Network {
    val numLayers: Int
    val sizes: IntArray
    val biases: Array<DoubleArray>
    val weights: Array<Array<DoubleArray>>

    private fun nextGaussian(): Double {
        val u1 = Random.nextDouble()
        val u2 = Random.nextDouble()
        return sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2)
    }

    constructor(sizes: IntArray) {
        this.numLayers = sizes.size
        this.sizes = sizes
        this.biases = Array(sizes.size - 1) { i ->
            DoubleArray(sizes[i + 1]) { 0.0 }
        }
        this.weights = Array(sizes.size - 1) { i ->
            val fanIn = sizes[i]
            val stdDev = 1.0 / sqrt(fanIn.toDouble())
            Array(sizes[i + 1]) { _ ->
                DoubleArray(sizes[i]) { nextGaussian() * stdDev }
            }
        }
    }

    fun feedForward(input: DoubleArray): DoubleArray {
        require(input.size == sizes[0]) { "Input size must match the size of the input layer" }
        var activation = input
        for (i in 0 until numLayers - 1) {
            val z = elementwiseAddition(matrixVectorMultiply(weights[i], activation), biases[i])
            activation = sigmoid(z)
        }
        return activation
    }


    fun evaluate(testData: List<Pair<DoubleArray, Int>>): Int {
        val testResults = testData.map { (x, y) ->
            val prediction = feedForward(x).withIndex().maxByOrNull { it.value }?.index ?: -1
            prediction to y
        }
        return testResults.count { (pred, actual) -> pred == actual }
    }


    fun stochasticGradientDescent(
        dataset: MNISTDataset,
        epochs: Int,
        miniBatchSize: Int,
        eta: Double
    ) {
        val trainingData = dataset.trainingImages.mapIndexed { index, image ->
            val doubleArray = image.map { bytes ->
                bytes.toList()
            }.flatten().toDoubleArray()

            Pair(doubleArray, dataset.trainingLabels[index])
        }
        val testData = dataset.testImages.mapIndexed { index, image ->
            val doubleArray = image.map { bytes ->
                bytes.toList()
            }.flatten().toDoubleArray()

            Pair(doubleArray, dataset.testLabels[index])
        }

        stochasticGradientDescent(trainingData, epochs, miniBatchSize, eta, testData)
    }

    fun stochasticGradientDescent(
        trainingData: List<Pair<DoubleArray, Int>>,
        epochs: Int,
        miniBatchSize: Int,
        eta: Double,
        testData: List<Pair<DoubleArray, Int>>? = null
    ) {
        val nTest = testData?.size
        val n = trainingData.size

        for (j in 0 until epochs) {
            val time1 = System.currentTimeMillis()
            val shuffledData = trainingData.shuffled()

            val miniBatches = shuffledData.chunked(miniBatchSize)

            val miniBatchesMatrix = Array(miniBatches.size) { i ->
                miniBatches[i]
            }

            miniBatchesMatrix.forEach { miniBatch ->
                updateMiniBatch(miniBatch, eta)
            }

            val time2 = System.currentTimeMillis()
            val timeTaken = (time2 - time1) / 1000.0

            if (testData != null) {
                println("Epoch $j: ${evaluate(testData)} / $nTest, took ${String.format("%.2f", timeTaken)} seconds")
            } else {
                println("Epoch $j complete in ${String.format("%.2f", timeTaken)} seconds")
            }
        }
    }

    fun updateMiniBatch(
        miniBatch: Array<Array<Pair<DoubleArray, Int>>>,
        eta: Double
    ) {
        miniBatch
    }


    fun updateMiniBatch(
        miniBatch: List<Pair<DoubleArray, Int>>,
        eta: Double
    ) {
        val nablaB = Array(biases.size) { i -> DoubleArray(biases[i].size) { 0.0 } }
        val nablaW = Array(weights.size) { i -> Array(weights[i].size) { DoubleArray(weights[i][0].size) { 0.0 } } }

        for ((x, y) in miniBatch) {
            val (deltaNablaB, deltaNablaW) = backprop(x, y)
            for (i in nablaB.indices) {
                for (j in nablaB[i].indices) {
                    nablaB[i][j] += deltaNablaB[i][j]
                }
            }
            for (i in nablaW.indices) {
                for (j in nablaW[i].indices) {
                    for (k in nablaW[i][j].indices) {
                        nablaW[i][j][k] += deltaNablaW[i][j][k]
                    }
                }
            }
        }

        for (i in weights.indices) {
            for (j in weights[i].indices) {
                for (k in weights[i][j].indices) {
                    weights[i][j][k] -= (eta / miniBatch.size) * nablaW[i][j][k]
                }
            }
        }

        for (i in biases.indices) {
            for (j in biases[i].indices) {
                biases[i][j] -= (eta / miniBatch.size) * nablaB[i][j]
            }
        }
    }

    /**
     * Return a tuple (nabla_b, nabla_w) representing the
     * gradient for the cost function C_x. nabla_b and
     * nabla_w are layer-by-layer arrays, similar
     * to this.biases and this.weights.
     */
    fun backprop(x: DoubleArray, y: Int): Pair<Array<DoubleArray>, Array<Array<DoubleArray>>> {
        // Initialize gradient arrays with zeros
        val nablaB = Array(biases.size) { i -> DoubleArray(biases[i].size) { 0.0 } }
        val nablaW = Array(weights.size) { i -> Array(weights[i].size) { DoubleArray(weights[i][0].size) { 0.0 } } }
        
        // Convert label to one-hot vector
        val yVec = vectorize(y, sizes.last())
        
        // Feedforward
        var activation = x
        val activations = mutableListOf<DoubleArray>()
        activations.add(x) // Store input layer activation
        val zs = mutableListOf<DoubleArray>() // Store all z vectors
        
        for (i in 0 until numLayers - 1) {
            val z = elementwiseAddition(matrixVectorMultiply(weights[i], activation), biases[i])
            zs.add(z)
            activation = sigmoid(z)
            activations.add(activation)
        }
        
        // Backward pass
        // Calculate delta for output layer
        var delta = elementwiseMultiply(
            costDerivative(activations.last(), yVec),
            sigmoidPrime(zs.last())
        )
        
        // Set gradients for output layer
        nablaB[nablaB.size - 1] = delta
        nablaW[nablaW.size - 1] = outerProduct(delta, activations[activations.size - 2])
        
        // Propagate error backwards through hidden layers
        for (l in 2 until numLayers) {
            val z = zs[zs.size - l]
            val sp = sigmoidPrime(z)
            val weightsTransposed = transpose(weights[weights.size - l + 1])
            delta = elementwiseMultiply(dotProduct(weightsTransposed, delta), sp)
            nablaB[nablaB.size - l] = delta
            nablaW[nablaW.size - l] = outerProduct(delta, activations[activations.size - l - 1])
        }
        
        return Pair(nablaB, nablaW)
    }

    override fun toString(): String {
        return "Network(numLayers=$numLayers, sizes=${sizes.contentToString()}, biases=${biases.copyOf(2).contentDeepToString()}, weights=${weights.copyOf(2).contentDeepToString()})"
    }

}