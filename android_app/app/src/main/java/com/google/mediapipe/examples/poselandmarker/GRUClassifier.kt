package com.google.mediapipe.examples.poselandmarker

import android.content.Context
import android.util.Log
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
import org.pytorch.Tensor
import java.io.File
import java.io.FileOutputStream

class GRUClassifier(private val context: Context) {

    private var module: Module? = null
    private val frameQueue = mutableListOf<FloatArray>()
    private val classLabels = arrayOf(
        "Barbell Biceps Curl",
        "Hammer Curl",
        "Push-up",
        "Shoulder Press"
    )

    private var currentModelFilename = "multitask_gru_mediapipe_mobile.ptl"

    companion object {
        private const val SEQUENCE_LENGTH = 30
        private const val FEATURE_SIZE = 99
        private const val TAG = "GRUClassifier"
    }

    init {
        loadModel(currentModelFilename)
    }

    fun switchModel(modelIndex: Int) {
        val newFilename = when (modelIndex) {
            0 -> "multitask_gru_mediapipe_mobile.ptl"
            1 -> "bilstm_attention_mediapipe_mobile.ptl"
            2 -> "tcn_mediapipe_mobile.ptl"
            else -> "multitask_gru_mediapipe_mobile.ptl"
        }

        if (newFilename != currentModelFilename || module == null) {
            loadModel(newFilename)
            currentModelFilename = newFilename
            frameQueue.clear()
        }
    }

    private fun loadModel(filename: String) {
        try {
            var modelPath = assetFilePath(context, filename)
            if (modelPath == null) {
                // Fallback filenames if exact match doesn't exist
                modelPath = assetFilePath(context, "multitask_gru_mediapipe_mobile.ptl")
                    ?: assetFilePath(context, "multitask_gru_mobile.ptl")
            }
            if (modelPath != null) {
                module = LiteModuleLoader.load(modelPath)
            } else {
                module = null
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load PyTorch module $filename: ${e.message}")
            module = null
        }
    }

    fun predict(features99: FloatArray): ClassifierPrediction {
        if (features99.size != FEATURE_SIZE) {
            return ClassifierPrediction("Feature Error")
        }

        if (frameQueue.size >= SEQUENCE_LENGTH) {
            frameQueue.removeAt(0)
        }
        frameQueue.add(features99.copyOf())

        if (frameQueue.size < SEQUENCE_LENGTH) {
            return ClassifierPrediction("Buffering (${frameQueue.size}/$SEQUENCE_LENGTH)")
        }

        return try {
            val activeModule = module ?: return ClassifierPrediction("Model Not Loaded")
            val flatBuffer = FloatArray(SEQUENCE_LENGTH * FEATURE_SIZE)
            var offset = 0

            for (frame in frameQueue) {
                System.arraycopy(frame, 0, flatBuffer, offset, FEATURE_SIZE)
                offset += FEATURE_SIZE
            }

            val inputTensor = Tensor.fromBlob(
                flatBuffer,
                longArrayOf(1, SEQUENCE_LENGTH.toLong(), FEATURE_SIZE.toLong())
            )

            val result = activeModule.forward(IValue.from(inputTensor))
            val (exerciseScores, formIsGood) = extractOutputs(result)

            val scores = exerciseScores ?: return ClassifierPrediction("Invalid Output")

            var maxIndex = 0
            var maxScore = scores[0]
            for (i in 1 until scores.size) {
                if (scores[i] > maxScore) {
                    maxScore = scores[i]
                    maxIndex = i
                }
            }
            val exerciseName = classLabels.getOrElse(maxIndex) { classLabels[0] }
            ClassifierPrediction(exerciseName, formIsGood)
        } catch (e: Exception) {
            ClassifierPrediction("Prediction Error")
        }
    }

    private fun extractOutputs(result: IValue?): Pair<FloatArray?, Boolean?> {
        if (result == null) return Pair(null, null)
        var exerciseScores: FloatArray? = null
        var formIsGood: Boolean? = null

        try {
            if (result.isTensor) {
                val data = result.toTensor().dataAsFloatArray
                if (data.size == 4) {
                    exerciseScores = data
                } else if (data.size >= 2) {
                    formIsGood = data[1] > data[0]
                }
            } else if (result.isTuple) {
                val outputs = result.toTuple()
                for (output in outputs) {
                    if (output.isTensor) {
                        val arr = output.toTensor().dataAsFloatArray
                        if (arr.size == 4) {
                            exerciseScores = arr
                        } else if (arr.size == 2) {
                            formIsGood = arr[1] > arr[0]
                        }
                    }
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error extracting output tensors: ${e.message}")
        }
        return Pair(exerciseScores, formIsGood)
    }

    private fun assetFilePath(context: Context, assetName: String): String? {
        val file = File(context.filesDir, assetName)
        if (file.exists() && file.length() > 0) return file.absolutePath

        return try {
            context.assets.open(assetName).use { inputStream ->
                FileOutputStream(file).use { outputStream ->
                    val buffer = ByteArray(4096)
                    var read: Int
                    while (inputStream.read(buffer).also { read = it } != -1) {
                        outputStream.write(buffer, 0, read)
                    }
                    outputStream.flush()
                }
            }
            file.absolutePath
        } catch (_: Exception) {
            null
        }
    }

    data class ClassifierPrediction(
        val exerciseName: String,
        val isGoodForm: Boolean? = null
    )
}