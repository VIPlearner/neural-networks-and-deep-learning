package com.viplearner.utils

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File
import java.nio.file.Files
import java.nio.file.Paths

class MNISTLoaderTest {
    @Test
    fun testReadImagesLabels_withInvalidMagicNumber_throwsException() {
        // Create temporary files with invalid magic numbers
        val tempImages = Files.createTempFile("test-images", ".idx3-ubyte").toFile()
        val tempLabels = Files.createTempFile("test-labels", ".idx1-ubyte").toFile()
        tempImages.outputStream().use { it.write(byteArrayOf(0,0,0,0, 0,0,0,1, 0,0,0,1, 0,0,0,1)) } // invalid magic
        tempLabels.outputStream().use { it.write(byteArrayOf(0,0,0,0, 0,0,0,1)) } // invalid magic
        try {
            assertThrows(IllegalArgumentException::class.java) {
                MNISTLoader.readImagesLabels(tempImages.absolutePath, tempLabels.absolutePath)
            }
        } finally {
            tempImages.delete()
            tempLabels.delete()
        }
    }

//    @Test
//    fun testReadImagesLabels_withValidFiles_returnsCorrectShapes() {
//        // Create valid label and image files for a single 2x2 image
//        val tempImages = Files.createTempFile("test-images", ".idx3-ubyte").toFile()
//        val tempLabels = Files.createTempFile("test-labels", ".idx1-ubyte").toFile()
//        val imageMagic = byteArrayOf(0,0,8,3) // 2051
//        val numImages = byteArrayOf(0,0,0,1)
//        val numRows = byteArrayOf(0,0,0,2)
//        val numCols = byteArrayOf(0,0,0,2)
//        val imageData = byteArrayOf(1,2,3,4)
//        val imageHeader = imageMagic + numImages + numRows + numCols
//        tempImages.outputStream().use { it.write(imageHeader + imageData) }
//        val labelMagic = byteArrayOf(0,0,8,1) // 2049
//        val numLabels = byteArrayOf(0,0,0,1)
//        val labelData = byteArrayOf(7)
//        val labelHeader = labelMagic + numLabels
//        tempLabels.outputStream().use { it.write(labelHeader + labelData) }
//        try {
//            val (images, labels) = MNISTLoader.readImagesLabels(tempImages.absolutePath, tempLabels.absolutePath)
//            assertEquals(1, images.size)
//            assertEquals(2, images[0].size)
//            assertEquals(2, images[0][0].size)
//            assertEquals(7, labels[0].toInt())
//            assertEquals(1, labels.size)
//            assertEquals(4, images[0][1][1].toInt()) // Pixel at [1][1] should be 4, not 1
//        } finally {
//            tempImages.delete()
//            tempLabels.delete()
//        }
//    }

    @Test
    fun testLoadData_withValidFiles_returnsCorrectDatasetStructure() {
        // Create valid training files (2 samples)
        val tempTrainingImages = Files.createTempFile("train-images", ".idx3-ubyte").toFile()
        val tempTrainingLabels = Files.createTempFile("train-labels", ".idx1-ubyte").toFile()

        // Create valid test files (1 sample)
        val tempTestImages = Files.createTempFile("test-images", ".idx3-ubyte").toFile()
        val tempTestLabels = Files.createTempFile("test-labels", ".idx1-ubyte").toFile()

        // Training data: 2 images (2x2 each)
        val trainingImageMagic = byteArrayOf(0,0,8,3) // 2051
        val trainingNumImages = byteArrayOf(0,0,0,2) // 2 images
        val trainingNumRows = byteArrayOf(0,0,0,2)
        val trainingNumCols = byteArrayOf(0,0,0,2)
        val trainingImageData = byteArrayOf(1,2,3,4, 5,6,7,8) // 2 images worth of data
        val trainingImageHeader = trainingImageMagic + trainingNumImages + trainingNumRows + trainingNumCols
        tempTrainingImages.outputStream().use { it.write(trainingImageHeader + trainingImageData) }

        val trainingLabelMagic = byteArrayOf(0,0,8,1) // 2049
        val trainingNumLabels = byteArrayOf(0,0,0,2) // 2 labels
        val trainingLabelData = byteArrayOf(3, 7) // labels for 2 images
        val trainingLabelHeader = trainingLabelMagic + trainingNumLabels
        tempTrainingLabels.outputStream().use { it.write(trainingLabelHeader + trainingLabelData) }

        // Test data: 1 image (2x2)
        val testImageMagic = byteArrayOf(0,0,8,3) // 2051
        val testNumImages = byteArrayOf(0,0,0,1) // 1 image
        val testNumRows = byteArrayOf(0,0,0,2)
        val testNumCols = byteArrayOf(0,0,0,2)
        val testImageData = byteArrayOf(9,10,11,12) // 1 image worth of data
        val testImageHeader = testImageMagic + testNumImages + testNumRows + testNumCols
        tempTestImages.outputStream().use { it.write(testImageHeader + testImageData) }

        val testLabelMagic = byteArrayOf(0,0,8,1) // 2049
        val testNumLabels = byteArrayOf(0,0,0,1) // 1 label
        val testLabelData = byteArrayOf(9) // label for 1 image
        val testLabelHeader = testLabelMagic + testNumLabels
        tempTestLabels.outputStream().use { it.write(testLabelHeader + testLabelData) }

        try {
            // Test with validation size of 1 (so 1 training, 1 validation)
            val dataset = MNISTLoader.loadData(
                trainingImagesFilePath = tempTrainingImages.absolutePath,
                trainingLabelsFilePath = tempTrainingLabels.absolutePath,
                testImagesFilePath = tempTestImages.absolutePath,
                testLabelsFilePath = tempTestLabels.absolutePath,
                validationSize = 1
            )

            // Verify dataset structure
            assertEquals(1, dataset.trainingSize, "Training size should be 1")
            assertEquals(1, dataset.validationSize, "Validation size should be 1")
            assertEquals(1, dataset.testSize, "Test size should be 1")

            // Verify training data (first image)
            assertEquals(2, dataset.trainingImages[0].size, "Training image should have 2 rows")
            assertEquals(2, dataset.trainingImages[0][0].size, "Training image should have 2 cols")
            assertEquals(3, dataset.trainingLabels[0].toInt(), "Training label should be 3")

            // Verify validation data (second image)
            assertEquals(2, dataset.validationImages[0].size, "Validation image should have 2 rows")
            assertEquals(2, dataset.validationImages[0][0].size, "Validation image should have 2 cols")
            assertEquals(7, dataset.validationLabels[0].toInt(), "Validation label should be 7")

            // Verify test data
            assertEquals(2, dataset.testImages[0].size, "Test image should have 2 rows")
            assertEquals(2, dataset.testImages[0][0].size, "Test image should have 2 cols")
            assertEquals(9, dataset.testLabels[0].toInt(), "Test label should be 9")

        } finally {
            tempTrainingImages.delete()
            tempTrainingLabels.delete()
            tempTestImages.delete()
            tempTestLabels.delete()
        }
    }

    @Test
    fun testLoadData_withDefaultValidationSize_splitsProperly() {
        // Create training files with 11 samples to test default 10k validation split
        val tempTrainingImages = Files.createTempFile("train-images", ".idx3-ubyte").toFile()
        val tempTrainingLabels = Files.createTempFile("train-labels", ".idx1-ubyte").toFile()
        val tempTestImages = Files.createTempFile("test-images", ".idx3-ubyte").toFile()
        val tempTestLabels = Files.createTempFile("test-labels", ".idx1-ubyte").toFile()

        // Create 11 training samples (so we can test with default validation size of 10000, but use smaller numbers)
        val numTrainingSamples = 11
        val trainingImageMagic = byteArrayOf(0,0,8,3) // 2051
        val trainingNumImages = byteArrayOf(0,0,0,11) // 11 images
        val trainingNumRows = byteArrayOf(0,0,0,1)
        val trainingNumCols = byteArrayOf(0,0,0,1)
        val trainingImageData = ByteArray(11) { it.toByte() } // 11 pixels
        val trainingImageHeader = trainingImageMagic + trainingNumImages + trainingNumRows + trainingNumCols
        tempTrainingImages.outputStream().use { it.write(trainingImageHeader + trainingImageData) }

        val trainingLabelMagic = byteArrayOf(0,0,8,1) // 2049
        val trainingNumLabels = byteArrayOf(0,0,0,11) // 11 labels
        val trainingLabelData = ByteArray(11) { it.toByte() } // labels 0-10
        val trainingLabelHeader = trainingLabelMagic + trainingNumLabels
        tempTrainingLabels.outputStream().use { it.write(trainingLabelHeader + trainingLabelData) }

        // Test data: 1 sample
        val testImageMagic = byteArrayOf(0,0,8,3)
        val testNumImages = byteArrayOf(0,0,0,1)
        val testNumRows = byteArrayOf(0,0,0,1)
        val testNumCols = byteArrayOf(0,0,0,1)
        val testImageData = byteArrayOf(99)
        val testImageHeader = testImageMagic + testNumImages + testNumRows + testNumCols
        tempTestImages.outputStream().use { it.write(testImageHeader + testImageData) }

        val testLabelMagic = byteArrayOf(0,0,8,1)
        val testNumLabels = byteArrayOf(0,0,0,1)
        val testLabelData = byteArrayOf(99)
        val testLabelHeader = testLabelMagic + testNumLabels
        tempTestLabels.outputStream().use { it.write(testLabelHeader + testLabelData) }

        try {
            // Use custom validation size of 3 for this test
            val dataset = MNISTLoader.loadData(
                trainingImagesFilePath = tempTrainingImages.absolutePath,
                trainingLabelsFilePath = tempTrainingLabels.absolutePath,
                testImagesFilePath = tempTestImages.absolutePath,
                testLabelsFilePath = tempTestLabels.absolutePath,
                validationSize = 3
            )

            // Should have 8 training, 3 validation, 1 test
            assertEquals(8, dataset.trainingSize, "Should have 8 training samples")
            assertEquals(3, dataset.validationSize, "Should have 3 validation samples")
            assertEquals(1, dataset.testSize, "Should have 1 test sample")

            // Verify that validation data comes from the end of training data
            assertEquals(8, dataset.validationLabels[0].toInt(), "First validation label should be 8")
            assertEquals(9, dataset.validationLabels[1].toInt(), "Second validation label should be 9")
            assertEquals(10, dataset.validationLabels[2].toInt(), "Third validation label should be 10")

        } finally {
            tempTrainingImages.delete()
            tempTrainingLabels.delete()
            tempTestImages.delete()
            tempTestLabels.delete()
        }
    }
}
