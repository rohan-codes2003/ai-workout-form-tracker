package com.google.mediapipe.examples.poselandmarker

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import kotlin.math.max
import kotlin.math.min

class OverlayView(context: Context?, attrs: AttributeSet?) : View(context, attrs) {

    private var results: PoseLandmarkerResult? = null
    private var pointPaint = Paint()
    private var linePaint = Paint()

    // HUD Paints
    private var textPaint = Paint()
    private var labelPaint = Paint()
    private var formPaint = Paint()
    private var cardBackgroundPaint = Paint()

    private var imageWidth: Int = 1
    private var imageHeight: Int = 1
    private var currentRunningMode: RunningMode = RunningMode.LIVE_STREAM

    // Real-time Dashboard State
    private var currentPrediction: String = "Detecting..."
    private var repCount: Int = 0
    private var formFeedback: String = "Neutral"
    private var isGoodForm: Boolean = true

    init {
        initPaints()
    }

    fun clear() {
        results = null
        currentPrediction = "Detecting..."
        repCount = 0
        formFeedback = "Neutral"
        isGoodForm = true
        invalidate()
    }

    private fun initPaints() {
        linePaint.color = ContextCompat.getColor(context!!, R.color.mp_color_primary)
        linePaint.strokeWidth = 10f
        linePaint.style = Paint.Style.STROKE

        pointPaint.color = Color.YELLOW
        pointPaint.strokeWidth = 12f
        pointPaint.style = Paint.Style.FILL

        // HUD Dashboard Text Styling
        textPaint.color = Color.WHITE
        textPaint.textSize = 44f
        textPaint.isAntiAlias = true
        textPaint.style = Paint.Style.FILL

        labelPaint.color = Color.LTGRAY
        labelPaint.textSize = 30f
        labelPaint.isAntiAlias = true
        labelPaint.style = Paint.Style.FILL

        formPaint.textSize = 38f
        formPaint.isAntiAlias = true
        formPaint.style = Paint.Style.FILL

        cardBackgroundPaint.color = Color.argb(225, 20, 24, 30)
        cardBackgroundPaint.style = Paint.Style.FILL
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val viewWidth = width.toFloat()
        val viewHeight = height.toFloat()

        if (imageWidth > 0 && imageHeight > 0 && viewWidth > 0f && viewHeight > 0f) {
            val scaleFactor = when (currentRunningMode) {
                RunningMode.IMAGE, RunningMode.VIDEO -> min(viewWidth / imageWidth, viewHeight / imageHeight)
                RunningMode.LIVE_STREAM -> max(viewWidth / imageWidth, viewHeight / imageHeight)
            }

            val scaledWidth = imageWidth * scaleFactor
            val scaledHeight = imageHeight * scaleFactor

            val offsetX = (viewWidth - scaledWidth) / 2f
            val offsetY = (viewHeight - scaledHeight) / 2f

            // 1. Draw Skeleton Keypoints & Connections centered on user body
            results?.let { poseLandmarkerResult ->
                for (landmarkList in poseLandmarkerResult.landmarks()) {
                    for (normalizedLandmark in landmarkList) {
                        val px = normalizedLandmark.x() * scaledWidth + offsetX
                        val py = normalizedLandmark.y() * scaledHeight + offsetY
                        canvas.drawPoint(px, py, pointPaint)
                    }

                    PoseLandmarker.POSE_LANDMARKS.forEach { connection ->
                        if (landmarkList.size > maxOf(connection.start(), connection.end())) {
                            val startLm = landmarkList[connection.start()]
                            val endLm = landmarkList[connection.end()]

                            val startX = startLm.x() * scaledWidth + offsetX
                            val startY = startLm.y() * scaledHeight + offsetY

                            val endX = endLm.x() * scaledWidth + offsetX
                            val endY = endLm.y() * scaledHeight + offsetY

                            canvas.drawLine(startX, startY, endX, endY, linePaint)
                        }
                    }
                }
            }
        }

        // 2. Draw Analytics Dashboard Card
        val panelMargin = 30f
        val topOffset = 260f
        val panelWidth = width - (panelMargin * 2)
        val panelHeight = 220f
        val cornerRadius = 24f

        canvas.drawRoundRect(
            panelMargin,
            topOffset,
            panelMargin + panelWidth,
            topOffset + panelHeight,
            cornerRadius,
            cornerRadius,
            cardBackgroundPaint
        )

        // Row 1: Exercise Name & Rep Counter
        canvas.drawText("EXERCISE", panelMargin + 30f, topOffset + 45f, labelPaint)
        canvas.drawText(currentPrediction, panelMargin + 30f, topOffset + 95f, textPaint)

        canvas.drawText("REPS", panelMargin + panelWidth - 160f, topOffset + 45f, labelPaint)
        canvas.drawText("$repCount", panelMargin + panelWidth - 130f, topOffset + 105f, textPaint)

        // Row 2: Form Feedback Output
        formPaint.color = when {
            formFeedback.startsWith("Warning", ignoreCase = true) -> Color.RED
            formFeedback.equals("Neutral", ignoreCase = true) -> Color.CYAN
            else -> Color.GREEN
        }
        canvas.drawText("FORM: ", panelMargin + 30f, topOffset + 170f, labelPaint)
        canvas.drawText(formFeedback, panelMargin + 140f, topOffset + 170f, formPaint)
    }

    fun setResults(
        poseLandmarkerResults: PoseLandmarkerResult?,
        imageHeight: Int,
        imageWidth: Int,
        runningMode: RunningMode = RunningMode.IMAGE,
        prediction: String = "",
        reps: Int = 0,
        feedback: String = "Neutral",
        goodForm: Boolean = true
    ) {
        results = poseLandmarkerResults
        this.imageHeight = imageHeight
        this.imageWidth = imageWidth
        this.currentRunningMode = runningMode
        if (prediction.isNotEmpty()) {
            this.currentPrediction = prediction
        }
        this.repCount = reps
        this.formFeedback = feedback
        this.isGoodForm = goodForm

        invalidate()
    }
}