package com.google.mediapipe.examples.poselandmarker

import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.sqrt

class KinematicsEngine {

    private var repCount = 0
    private var isFlexed = false

    private var lastFormStatus = "Neutral"
    private var isFormCorrect = true

    // Stores the currently detected exercise
    private var currentExercise = ""

    // Motion tracking buffers
    private val angleHistory = mutableListOf<Double>()
    private val wristYHistory = mutableListOf<Float>()

    /**
     * Resets the rep counter and form state.
     */
    fun reset() {
        repCount = 0
        isFlexed = false
        lastFormStatus = "Neutral"
        isFormCorrect = true
        currentExercise = ""
        angleHistory.clear()
        wristYHistory.clear()
    }

    private fun resetCounter() {
        repCount = 0
        isFlexed = false
        lastFormStatus = "Neutral"
        isFormCorrect = true
    }

    /**
     * Checks whether the detected exercise has changed.
     * If it has changed, the rep counter is reset to 0.
     */
    private fun onExerciseChanged(newExercise: String) {
        val exercise = newExercise.trim()

        // Ignore empty, buffering, or temporary detection labels
        if (exercise.isBlank() ||
            exercise.startsWith("Detecting", ignoreCase = true) ||
            exercise.startsWith("Buffering", ignoreCase = true) ||
            exercise.contains("Error", ignoreCase = true)
        ) {
            return
        }

        if (!exercise.equals(currentExercise, ignoreCase = true)) {
            currentExercise = exercise
            resetCounter()
        }
    }

    private fun checkIsActivelyExercising(elbowAngle: Double, wristY: Float): Boolean {
        // Track elbow angle history over 15 frames (~0.5 sec)
        if (angleHistory.size >= 15) {
            angleHistory.removeAt(0)
        }
        angleHistory.add(elbowAngle)

        if (wristYHistory.size >= 15) {
            wristYHistory.removeAt(0)
        }
        wristYHistory.add(wristY)

        if (angleHistory.size < 5) {
            return false // Default to Neutral during initial buffer
        }

        val maxAngle = angleHistory.maxOrNull() ?: elbowAngle
        val minAngle = angleHistory.minOrNull() ?: elbowAngle
        val angleDelta = maxAngle - minAngle

        val maxWristY = wristYHistory.maxOrNull() ?: wristY
        val minWristY = wristYHistory.minOrNull() ?: wristY
        val wristDelta = maxWristY - minWristY

        // Active exercise movement requires significant joint angular change (>=10 deg) or vertical wrist displacement (>=0.05)
        return angleDelta >= 10.0 || wristDelta >= 0.05f
    }

    /**
     * Processes pose landmarks and returns the exercise evaluation.
     */
    fun processPose(
        result: PoseLandmarkerResult?,
        exercise: String = "Barbell Biceps Curl",
        modelFormIsGood: Boolean? = null
    ): EvaluationResult {

        if (result == null || result.landmarks().isEmpty() || result.landmarks()[0].isEmpty()) {
            return EvaluationResult(
                repCount,
                "Neutral",
                true
            )
        }

        val landmarks = result.landmarks()[0]

        // Refine detected exercise with posture kinematics
        val resolvedExercise = if (landmarks.size >= 25) {
            resolveExercise(landmarks, exercise)
        } else {
            exercise
        }

        // Reset counter and update state whenever exercise prediction changes
        onExerciseChanged(resolvedExercise)

        if (landmarks.size >= 25) {

            val shoulder = landmarks[11]
            val elbow = landmarks[13]
            val wrist = landmarks[15]
            val hip = landmarks[23]

            val elbowAngle = calculateAngle(
                shoulder.x(), shoulder.y(),
                elbow.x(), elbow.y(),
                wrist.x(), wrist.y()
            )

            val isActivelyExercising = checkIsActivelyExercising(elbowAngle, wrist.y())

            if (!isActivelyExercising) {
                lastFormStatus = "Neutral"
                isFormCorrect = true
            } else {
                val exerciseLower = currentExercise.lowercase()

                when {
                    // 1. Barbell Biceps Curl
                    exerciseLower.contains("barbell") || exerciseLower.contains("biceps curl") -> {
                        if (elbowAngle < 50 && !isFlexed) {
                            isFlexed = true
                        } else if (elbowAngle > 150 && isFlexed) {
                            repCount++
                            isFlexed = false
                        }

                        if (shoulder.y() > elbow.y()) {
                            lastFormStatus = "Warning: Elbow Flaring"
                            isFormCorrect = false
                        } else {
                            lastFormStatus = "Good Form"
                            isFormCorrect = true
                        }
                    }

                    // 2. Hammer Curl
                    exerciseLower.contains("hammer") -> {
                        if (elbowAngle < 55 && !isFlexed) {
                            isFlexed = true
                        } else if (elbowAngle > 145 && isFlexed) {
                            repCount++
                            isFlexed = false
                        }

                        if (shoulder.y() > elbow.y()) {
                            lastFormStatus = "Warning: Elbow Flaring"
                            isFormCorrect = false
                        } else {
                            lastFormStatus = "Good Form"
                            isFormCorrect = true
                        }
                    }

                    // 3. Push-up
                    exerciseLower.contains("push") -> {
                        if (elbowAngle < 90 && !isFlexed) {
                            isFlexed = true
                        } else if (elbowAngle > 160 && isFlexed) {
                            repCount++
                            isFlexed = false
                        }

                        if (hip.y() > shoulder.y() + 0.15f) {
                            lastFormStatus = "Warning: Hip Sagging"
                            isFormCorrect = false
                        } else {
                            lastFormStatus = "Good Form"
                            isFormCorrect = true
                        }
                    }

                    // 4. Shoulder Press
                    exerciseLower.contains("press") || exerciseLower.contains("shoulder") -> {
                        if (elbowAngle < 90 && !isFlexed) {
                            isFlexed = true
                        } else if (elbowAngle > 150 && wrist.y() < shoulder.y() && isFlexed) {
                            repCount++
                            isFlexed = false
                        }

                        if (wrist.y() > shoulder.y() && !isFlexed && elbowAngle > 120) {
                            lastFormStatus = "Warning: Press Higher"
                            isFormCorrect = false
                        } else {
                            lastFormStatus = "Good Form"
                            isFormCorrect = true
                        }
                    }

                    // Fallback for any general curl
                    else -> {
                        if (elbowAngle < 50 && !isFlexed) {
                            isFlexed = true
                        } else if (elbowAngle > 150 && isFlexed) {
                            repCount++
                            isFlexed = false
                        }

                        if (shoulder.y() > elbow.y()) {
                            lastFormStatus = "Warning: Elbow Flaring"
                            isFormCorrect = false
                        } else {
                            lastFormStatus = "Good Form"
                            isFormCorrect = true
                        }
                    }
                }

                // Integrate multi-task model form score if provided and no kinematic error is overriding
                if (modelFormIsGood == false && isFormCorrect) {
                    lastFormStatus = "Warning: Poor Form (Model)"
                    isFormCorrect = false
                }
            }
        }

        return EvaluationResult(
            repCount,
            lastFormStatus,
            isFormCorrect
        )
    }

    private fun resolveExercise(
        landmarks: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>,
        rawModelPrediction: String
    ): String {
        val leftShoulder = landmarks[11]
        val rightShoulder = landmarks[12]
        val leftWrist = landmarks[15]
        val rightWrist = landmarks[16]
        val leftHip = landmarks[23]
        val rightHip = landmarks[24]

        val shoulderY = (leftShoulder.y() + rightShoulder.y()) / 2f
        val wristY = (leftWrist.y() + rightWrist.y()) / 2f
        val hipY = (leftHip.y() + rightHip.y()) / 2f

        val shoulderX = (leftShoulder.x() + rightShoulder.x()) / 2f
        val hipX = (leftHip.x() + rightHip.x()) / 2f

        // 1. Hands Overhead -> Shoulder Press
        if (wristY < shoulderY) {
            return "Shoulder Press"
        }

        // 2. Horizontal / Plank posture -> Push-up
        if (abs(shoulderX - hipX) > abs(shoulderY - hipY) && wristY >= shoulderY) {
            return "Push-up"
        }

        // 3. Standing Vertically (hipY > shoulderY + 0.15f)
        if (hipY > shoulderY + 0.15f) {
            // Standing vertically cannot be a Push-up
            if (rawModelPrediction.equals("Push-up", ignoreCase = true) ||
                rawModelPrediction.startsWith("Detecting", ignoreCase = true) ||
                rawModelPrediction.startsWith("Buffering", ignoreCase = true)
            ) {
                return "Barbell Biceps Curl"
            }

            if (rawModelPrediction.contains("Hammer", ignoreCase = true)) {
                return "Hammer Curl"
            }

            if (rawModelPrediction.contains("Curl", ignoreCase = true) || rawModelPrediction.contains("Bicep", ignoreCase = true)) {
                return "Barbell Biceps Curl"
            }
        }

        return if (rawModelPrediction.isBlank()) "Barbell Biceps Curl" else rawModelPrediction
    }

    private fun calculateAngle(
        ax: Float, ay: Float,
        bx: Float, by: Float,
        cx: Float, cy: Float
    ): Double {

        val v1x = ax - bx
        val v1y = ay - by

        val v2x = cx - bx
        val v2y = cy - by

        val dot = v1x * v2x + v1y * v2y

        val mag1 = sqrt(v1x * v1x + v1y * v1y)
        val mag2 = sqrt(v2x * v2x + v2y * v2y)

        if (mag1 == 0f || mag2 == 0f) {
            return 0.0
        }

        val cosTheta = (dot / (mag1 * mag2))
            .coerceIn(-1.0f, 1.0f)

        return Math.toDegrees(
            acos(cosTheta.toDouble())
        )
    }

    /**
     * Result returned to CameraFragment and OverlayView.
     */
    data class EvaluationResult(
        val repCount: Int,
        val formStatus: String,
        val isGoodForm: Boolean
    )
}