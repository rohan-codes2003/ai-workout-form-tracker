/*
 * Copyright 2023 The TensorFlow Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.google.mediapipe.examples.poselandmarker

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.SystemClock
import android.util.Log
import androidx.annotation.VisibleForTesting
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult

class PoseLandmarkerHelper(
    var minPoseDetectionConfidence: Float = DEFAULT_POSE_DETECTION_CONFIDENCE,
    var minPoseTrackingConfidence: Float = DEFAULT_POSE_TRACKING_CONFIDENCE,
    var minPosePresenceConfidence: Float = DEFAULT_POSE_PRESENCE_CONFIDENCE,
    var currentModel: Int = MODEL_POSE_LANDMARKER_FULL,
    var currentDelegate: Int = DELEGATE_CPU,
    var currentClassifierModel: Int = MODEL_CLASSIFIER_MULTI_TASK_GRU,
    var runningMode: RunningMode = RunningMode.IMAGE,
    val context: Context,
    val poseLandmarkerHelperListener: LandmarkerListener? = null
) {
    private val gruClassifier = GRUClassifier(context)
    private var poseLandmarker: PoseLandmarker? = null

    init {
        gruClassifier.switchModel(currentClassifierModel)
        setupPoseLandmarker()
    }

    fun clearPoseLandmarker() {
        poseLandmarker?.close()
        poseLandmarker = null
    }

    fun isClose(): Boolean {
        return poseLandmarker == null
    }

    fun setClassifierModel(modelIndex: Int) {
        currentClassifierModel = modelIndex
        gruClassifier.switchModel(modelIndex)
    }

    fun setupPoseLandmarker() {
        val baseOptionBuilder = BaseOptions.builder()

        when (currentDelegate) {
            DELEGATE_CPU -> baseOptionBuilder.setDelegate(Delegate.CPU)
            DELEGATE_GPU -> baseOptionBuilder.setDelegate(Delegate.GPU)
        }

        val modelName = when (currentModel) {
            MODEL_POSE_LANDMARKER_FULL -> "pose_landmarker_full.task"
            MODEL_POSE_LANDMARKER_LITE -> "pose_landmarker.task"
            MODEL_POSE_LANDMARKER_HEAVY -> "pose_landmarker_heavy.task"
            else -> "pose_landmarker.task"
        }

        baseOptionBuilder.setModelAssetPath(modelName)

        try {
            val baseOptions = baseOptionBuilder.build()
            val builder = PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setMinPoseDetectionConfidence(minPoseDetectionConfidence)
                .setMinTrackingConfidence(minPoseTrackingConfidence)
                .setMinPosePresenceConfidence(minPosePresenceConfidence)
                .setRunningMode(runningMode)

            if (runningMode == RunningMode.LIVE_STREAM) {
                builder.setResultListener(this::returnLivestreamResult)
                    .setErrorListener(this::returnLivestreamError)
            }

            val options = builder.build()
            poseLandmarker = PoseLandmarker.createFromOptions(context, options)
        } catch (e: IllegalStateException) {
            poseLandmarkerHelperListener?.onError(
                "Pose Landmarker failed to initialize. See error logs for details"
            )
            Log.e(TAG, "MediaPipe failed to load model with error: " + e.message)
        } catch (e: RuntimeException) {
            poseLandmarkerHelperListener?.onError(
                "Pose Landmarker failed to initialize. See error logs for details",
                GPU_ERROR
            )
            Log.e(TAG, "Image classifier failed to load model with error: " + e.message)
        }
    }

    fun detectLiveStream(
        imageProxy: ImageProxy,
        isFrontCamera: Boolean
    ) {
        if (runningMode != RunningMode.LIVE_STREAM) {
            throw IllegalArgumentException(
                "Attempting to call detectLiveStream when not using RunningMode.LIVE_STREAM"
            )
        }
        val frameTime = SystemClock.uptimeMillis()

        val bitmapBuffer = Bitmap.createBitmap(
            imageProxy.width,
            imageProxy.height,
            Bitmap.Config.ARGB_8888
        )
        imageProxy.use { bitmapBuffer.copyPixelsFromBuffer(imageProxy.planes[0].buffer) }
        imageProxy.close()

        val matrix = Matrix().apply {
            postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
        }

        var rotatedBitmap = Bitmap.createBitmap(
            bitmapBuffer, 0, 0, bitmapBuffer.width, bitmapBuffer.height, matrix, true
        )

        if (isFrontCamera) {
            val flipMatrix = Matrix().apply {
                postScale(-1f, 1f, rotatedBitmap.width / 2f, rotatedBitmap.height / 2f)
            }
            rotatedBitmap = Bitmap.createBitmap(
                rotatedBitmap, 0, 0, rotatedBitmap.width, rotatedBitmap.height, flipMatrix, true
            )
        }

        val mpImage = BitmapImageBuilder(rotatedBitmap).build()
        detectAsync(mpImage, frameTime)
    }

    @VisibleForTesting
    fun detectAsync(mpImage: MPImage, frameTime: Long) {
        poseLandmarker?.detectAsync(mpImage, frameTime)
    }

    fun detectImage(image: Bitmap): ResultBundle? {
        if (runningMode != RunningMode.IMAGE) {
            throw IllegalArgumentException(
                "Attempting to call detectImage when not using RunningMode.IMAGE"
            )
        }
        val startTime = SystemClock.uptimeMillis()
        val mpImage = BitmapImageBuilder(image).build()
        val landmarkResult = poseLandmarker?.detect(mpImage) ?: return null
        val inferenceTime = SystemClock.uptimeMillis() - startTime

        return ResultBundle(
            listOf(landmarkResult),
            inferenceTime,
            image.height,
            image.width,
            "Static Image"
        )
    }

    fun detectVideoFile(
        videoUri: Uri,
        inferenceIntervalMs: Long
    ): ResultBundle? {
        if (runningMode != RunningMode.VIDEO) {
            throw IllegalArgumentException(
                "Attempting to call detectVideoFile when not using RunningMode.VIDEO"
            )
        }
        val startTime = SystemClock.uptimeMillis()
        var didErrorOccurred = false

        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(context, videoUri)
        val videoLengthMs =
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong()
        val firstFrame = retriever.getFrameAtTime(0)
        val width = firstFrame?.width ?: 1
        val height = firstFrame?.height ?: 1

        val resultList = mutableListOf<PoseLandmarkerResult>()
        val numberOfFramesToRead = videoLengthMs?.div(inferenceIntervalMs)

        if (numberOfFramesToRead != null) {
            for (i in 0..numberOfFramesToRead) {
                if (didErrorOccurred) break
                val timestampUs = i * inferenceIntervalMs * 1000
                val frame = retriever.getFrameAtTime(
                    timestampUs, MediaMetadataRetriever.OPTION_CLOSEST
                ) ?: continue

                val mpImage = BitmapImageBuilder(frame).build()
                poseLandmarker?.detectForVideo(mpImage, i * inferenceIntervalMs)?.let { result ->
                    resultList.add(result)
                } ?: run {
                    didErrorOccurred = true
                }
            }
        }
        retriever.release()

        val inferenceTime = SystemClock.uptimeMillis() - startTime
        return if (didErrorOccurred) null else ResultBundle(
            resultList,
            inferenceTime,
            height,
            width,
            "Video File"
        )
    }

    private fun returnLivestreamResult(
        result: PoseLandmarkerResult,
        input: MPImage
    ) {
        val finishTimeMs = SystemClock.uptimeMillis()
        val inferenceTime = finishTimeMs - result.timestampMs()

        var exerciseName = "Detecting..."
        var modelFormPrediction: Boolean? = null

        if (result.landmarks().isNotEmpty()) {
            val landmarks = result.landmarks()[0]
            val features99 = buildNormalizedFeatures(landmarks)
            val predictionResult = gruClassifier.predict(features99)
            exerciseName = predictionResult.exerciseName
            modelFormPrediction = predictionResult.isGoodForm
        }

        poseLandmarkerHelperListener?.onResults(
            ResultBundle(
                listOf(result),
                inferenceTime,
                input.height,
                input.width,
                exerciseName,
                modelFormPrediction
            )
        )
    }

    private fun buildNormalizedFeatures(landmarks: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>): FloatArray {
        val leftHip = if (landmarks.size > 23) landmarks[23] else null
        val rightHip = if (landmarks.size > 24) landmarks[24] else null

        val midHipX = if (leftHip != null && rightHip != null) (leftHip.x() + rightHip.x()) / 2f else 0.5f
        val midHipY = if (leftHip != null && rightHip != null) (leftHip.y() + rightHip.y()) / 2f else 0.5f
        val midHipZ = if (leftHip != null && rightHip != null) (leftHip.z() + rightHip.z()) / 2f else 0.0f

        val features = FloatArray(99)
        var idx = 0
        val limit = if (landmarks.size < 33) landmarks.size else 33
        for (i in 0 until limit) {
            val lm = landmarks[i]
            features[idx++] = lm.x() - midHipX
            features[idx++] = lm.y() - midHipY
            features[idx++] = lm.z() - midHipZ
        }
        return features
    }

    private fun returnLivestreamError(error: RuntimeException) {
        poseLandmarkerHelperListener?.onError(
            error.message ?: "An unknown error has occurred"
        )
    }

    companion object {
        const val TAG = "PoseLandmarkerHelper"
        const val DELEGATE_CPU = 0
        const val DELEGATE_GPU = 1
        const val MODEL_POSE_LANDMARKER_FULL = 0
        const val MODEL_POSE_LANDMARKER_LITE = 1
        const val MODEL_POSE_LANDMARKER_HEAVY = 2
        const val MODEL_CLASSIFIER_MULTI_TASK_GRU = 0
        const val MODEL_CLASSIFIER_BILSTM_ATTENTION = 1
        const val MODEL_CLASSIFIER_1D_TCN = 2
        const val DEFAULT_POSE_DETECTION_CONFIDENCE = 0.5F
        const val DEFAULT_POSE_TRACKING_CONFIDENCE = 0.5F
        const val DEFAULT_POSE_PRESENCE_CONFIDENCE = 0.5F
        const val OTHER_ERROR = 0
        const val GPU_ERROR = 1
    }

    data class ResultBundle(
        val results: List<PoseLandmarkerResult>,
        val inferenceTime: Long,
        val inputImageHeight: Int,
        val inputImageWidth: Int,
        val prediction: String = "",
        val modelFormPrediction: Boolean? = null
    )

    interface LandmarkerListener {
        fun onError(error: String, errorCode: Int = OTHER_ERROR)
        fun onResults(resultBundle: ResultBundle)
    }
}