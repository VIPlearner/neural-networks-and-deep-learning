package com.viplearner.utils

import java.io.DataInputStream
import java.io.FileInputStream

const val basePath = "/Users/nombaadmin/Documents/neural-netwoks-and-deep-learning/src/main/kotlin"
const val _trainingImagesFilePath = "$basePath/data/train-images.idx3-ubyte"
const val _trainingLabelsFilePath = "$basePath/data/train-labels.idx1-ubyte"
const val _testImagesFilePath = "$basePath/data/t10k-images.idx3-ubyte"
const val _testLabelsFilePath = "$basePath/data/t10k-labels.idx1-ubyte"

data class MNISTDataset(
    val trainingImages: List<Array<DoubleArray>>,
    val trainingLabels: IntArray,
    val validationImages: List<Array<DoubleArray>>,
    val validationLabels: IntArray,
    val testImages: List<Array<DoubleArray>>,
    val testLabels: IntArray
) {
    val trainingSize: Int get() = trainingImages.size
    val validationSize: Int get() = validationImages.size
    val testSize: Int get() = testImages.size

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false

        other as MNISTDataset

        if (trainingImages != other.trainingImages) return false
        if (!trainingLabels.contentEquals(other.trainingLabels)) return false
        if (validationImages != other.validationImages) return false
        if (!validationLabels.contentEquals(other.validationLabels)) return false
        if (testImages != other.testImages) return false
        if (!testLabels.contentEquals(other.testLabels)) return false

        return true
    }

    override fun hashCode(): Int {
        var result = trainingImages.hashCode()
        result = 31 * result + trainingLabels.contentHashCode()
        result = 31 * result + validationImages.hashCode()
        result = 31 * result + validationLabels.contentHashCode()
        result = 31 * result + testImages.hashCode()
        result = 31 * result + testLabels.contentHashCode()
        return result
    }
}

object MNISTLoader {
    fun readImagesLabels(imagesFilePath: String, labelsFilePath: String): Pair<List<Array<DoubleArray>>, IntArray> {
        // Read labels
        val labelsStream = DataInputStream(FileInputStream(labelsFilePath))
        val labelsMagic = labelsStream.readInt()
        val labelsSize = labelsStream.readInt()
        require(labelsMagic == 2049) { "Magic number mismatch, expected 2049, got $labelsMagic" }
        val labels = ByteArray(labelsSize)
        labelsStream.readFully(labels)
        labelsStream.close()


        // Read images
        val imagesStream = DataInputStream(FileInputStream(imagesFilePath))
        val imagesMagic = imagesStream.readInt()
        val imagesSize = imagesStream.readInt()
        val rows = imagesStream.readInt()
        val cols = imagesStream.readInt()
        require(imagesMagic == 2051) { "Magic number mismatch, expected 2051, got $imagesMagic" }
        val imageData = ByteArray(imagesSize * rows * cols)
        imagesStream.readFully(imageData)
        imagesStream.close()

        val images = List(imagesSize) { idx ->
            Array(rows) { row ->
                DoubleArray(cols) { col ->
                    val pixelIdx = idx * rows * cols + row * cols + col
                    // Convert signed byte to unsigned, then normalize to [0,1]
                    (imageData[pixelIdx].toInt() and 0xFF) / 255.0
                }
            }
        }
        return Pair(images, labels.map(Byte::toInt).toIntArray())
    }

    fun loadData(
        trainingImagesFilePath: String = _trainingImagesFilePath,
        trainingLabelsFilePath: String = _trainingLabelsFilePath,
        testImagesFilePath: String = _testImagesFilePath,
        testLabelsFilePath: String = _testLabelsFilePath,
        validationSize: Int = 10000
    ): MNISTDataset {
        val (allTrainingImages, allTrainingLabels) = readImagesLabels(trainingImagesFilePath, trainingLabelsFilePath)
        val (testImages, testLabels) = readImagesLabels(testImagesFilePath, testLabelsFilePath)

        // Split training data into training and validation
        val trainingImages = allTrainingImages.take(allTrainingImages.size - validationSize)
        val trainingLabels = allTrainingLabels.sliceArray(0 until allTrainingLabels.size - validationSize)

        val validationImages = allTrainingImages.takeLast(validationSize)
        val validationLabels = allTrainingLabels.sliceArray(allTrainingLabels.size - validationSize until allTrainingLabels.size)

        return MNISTDataset(
            trainingImages = trainingImages,
            trainingLabels = trainingLabels,
            validationImages = validationImages,
            validationLabels = validationLabels,
            testImages = testImages,
            testLabels = testLabels
        )
    }
}

fun main() {
    val dataset = MNISTLoader.loadData()
    println("Training set size: ${dataset.trainingSize}")
    println("Validation set size: ${dataset.validationSize}")
    println("Test set size: ${dataset.testSize}")
}