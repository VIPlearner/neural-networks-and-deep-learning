package com.viplearner

import com.viplearner.utils.MNISTDataset
import com.viplearner.utils.costDerivative
import com.viplearner.utils.dotProduct
import com.viplearner.utils.elementwiseAddition
import com.viplearner.utils.elementwiseMultiply
import com.viplearner.utils.matrixVectorMultiply
import com.viplearner.utils.outerProduct
import com.viplearner.utils.sigmoid
import com.viplearner.utils.sigmoidPrime
import com.viplearner.utils.transpose
import com.viplearner.utils.vectorize
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random


interface CostFunction {
    fun fn(a: DoubleArray, y: DoubleArray): Double
    fun delta(z: DoubleArray, a: DoubleArray, y: DoubleArray): DoubleArray
}

class QuadraticCost : CostFunction {
    override fun fn(a: DoubleArray, y: DoubleArray): Double {
        return 0.5 * a.zip(y).sumOf { (ai, yi) -> (ai - yi) * (ai - yi) }
    }

    override fun delta(z: DoubleArray, a: DoubleArray, y: DoubleArray): DoubleArray {
        return elementwiseMultiply(costDerivative(a, y), sigmoidPrime(z))
    }
}

class CrossEntropyCost : CostFunction {
    override fun fn(a: DoubleArray, y: DoubleArray): Double {
        return -a.zip(y).sumOf { (ai, yi) -> yi * ln(ai) + (1 - yi) * ln(1 - ai) }
    }

    override fun delta(z: DoubleArray, a: DoubleArray, y: DoubleArray): DoubleArray {
        return costDerivative(a, y)
    }
}

class NetworkV2 {
    val numLayers: Int
    val sizes: IntArray
    val biases: Array<DoubleArray>
    val weights: Array<Array<DoubleArray>>
    val costFunction: CostFunction

    private fun nextGaussian(): Double {
        val u1 = Random.nextDouble()
        val u2 = Random.nextDouble()
        return sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2)
    }

    constructor(sizes: IntArray, costFunction: CostFunction = CrossEntropyCost()) {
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
        this.costFunction = costFunction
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
        eta: Double,
        lambda: Double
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

        stochasticGradientDescent(trainingData, epochs, miniBatchSize, eta, lambda, testData)
    }

    fun stochasticGradientDescent(
        trainingData: List<Pair<DoubleArray, Int>>,
        epochs: Int,
        miniBatchSize: Int,
        eta: Double,
        lambda: Double,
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
                updateMiniBatch(miniBatch, eta, lambda, n)
            }

            val time2 = System.currentTimeMillis()
            val timeTaken = (time2 - time1) / 1000.0

            if (testData != null) {
                println("Epoch $j: ${evaluate(testData)} / $nTest, took ${String.format("%.2f", timeTaken)} seconds")
            } else {
                println("Epoch $j complete in ${String.format("%.2f", timeTaken)} seconds")
            }
//
////            monitor training cost
//            val cost = totalCost(trainingData, lambda)
//            println("Training cost: ${String.format("%.4f", cost)}")
//            //monitor training accuracy
//            val accuracy = accuracy(trainingData)
//            println("Training accuracy: ${String.format("%.4f", accuracy * 100)}%")
////            monitor evaluation cost
//            if (testData != null) {
//                val evalCost = totalCost(testData, lambda)
//                println("Evaluation cost: ${String.format("%.4f", evalCost)}")
//                val evalAccuracy = accuracy(testData)
//                println("Evaluation accuracy: ${String.format("%.4f", evalAccuracy * 100)}%")
//            }
        }
    }


    fun updateMiniBatch(
        miniBatch: List<Pair<DoubleArray, Int>>,
        eta: Double,
        lambda: Double,
        trainingDataSize: Int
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
                    weights[i][j][k] = (1 - eta * (lambda / trainingDataSize)) * weights[i][j][k] - (eta / miniBatch.size) * nablaW[i][j][k]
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
        var delta = costFunction.delta(zs.last(), activations.last(), yVec)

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

    fun accuracy(data: List<Pair<DoubleArray, Int>>): Double {
        val correct = evaluate(data)
        return correct.toDouble() / data.size
    }

    fun totalCost(data: List<Pair<DoubleArray, Int>>, lambda: Double): Double {
        var totalCost = 0.0
        for ((x, y) in data) {
            val a = feedForward(x)
            val yVec = vectorize(y, sizes.last())
            totalCost += costFunction.fn(a, yVec)
        }
        // Add regularization term
        val sumWeightsSquared = weights.sumOf { layer ->
            layer.sumOf { neuronWeights ->
                neuronWeights.sumOf { w -> w * w }
            }
        }
        totalCost += 0.5 * (lambda) * sumWeightsSquared
        return totalCost
    }

    override fun toString(): String {
        return "Network(numLayers=$numLayers, sizes=${sizes.contentToString()}, biases=${biases.copyOf(2).contentDeepToString()}, weights=${weights.copyOf(2).contentDeepToString()})"
    }

}