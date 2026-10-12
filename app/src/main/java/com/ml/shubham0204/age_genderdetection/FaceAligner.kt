package com.ml.shubham0204.age_genderdetection

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.Rect
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark

// Cuts the face out the same way UTKFace chips ( the training data ) are cut.
// The chips are aligned by the eyes. Measured with YuNet on 20 chips 200 × 200
// ( YuNet on 20 UTKFace chips ):
//   eye on the image left  -> ( 58.7 , 56.5 ), eye on the image right -> ( 137.5 , 56.4 )
//   detector box: side ≈ chip side ( × 0.99 ), chip centre 0.14 box sides below the box centre
object FaceAligner {

    // Eye positions as fractions of the chip side
    private const val EYE_LEFT_X = 58.7f / 200f
    private const val EYE_RIGHT_X = 137.5f / 200f
    private const val EYE_Y = 56.5f / 200f

    // Fallback when ML Kit gives no eye landmarks: square around the box, shifted down
    private const val BOX_SCALE = 0.99f
    private const val BOX_SHIFT_DOWN = 0.14f

    private val paint = Paint( Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG )

    // Returns a width × height crop; areas outside the photo are filled with black.
    fun align( image : Bitmap , face : Face , width : Int , height : Int ) : Bitmap {
        val left = face.getLandmark( FaceLandmark.LEFT_EYE )?.position
        val right = face.getLandmark( FaceLandmark.RIGHT_EYE )?.position
        val matrix = if ( left != null && right != null ) {
            // ML Kit LEFT_EYE is the subject's left eye, i.e. on the image right. Sort by x instead.
            val ( a , b ) = if ( left.x <= right.x ) left to right else right to left
            eyesMatrix( a , b , width , height )
        } else {
            boxMatrix( face.boundingBox , width , height )
        }
        val out = Bitmap.createBitmap( width , height , Bitmap.Config.ARGB_8888 )
        Canvas( out ).apply {
            drawColor( Color.BLACK )
            drawBitmap( image , matrix , paint )
        }
        return out
    }

    // The same crop made from a stored square ( Squares.fromFace ): eyes in square pixels; without eyes — the face box,
    // which is the central half of the square by construction.
    fun alignSquare( sq : FaceSquare , width : Int , height : Int ) : Bitmap {
        val eyes = sq.eyes
        val matrix = if ( eyes != null && eyes.size == 2 ) {
            val ( a , b ) = if ( eyes[ 0 ].x <= eyes[ 1 ].x ) eyes[ 0 ] to eyes[ 1 ] else eyes[ 1 ] to eyes[ 0 ]
            eyesMatrix( a , b , width , height )
        } else {
            val side = sq.square.width
            boxMatrix( Rect( side / 4 , side / 4 , 3 * side / 4 , 3 * side / 4 ) , width , height )
        }
        val out = Bitmap.createBitmap( width , height , Bitmap.Config.ARGB_8888 )
        Canvas( out ).apply {
            drawColor( Color.BLACK )
            drawBitmap( sq.square , matrix , paint )
        }
        return out
    }

    // Similarity transform ( rotation + uniform scale + shift ) taking the two eyes to their chip positions.
    private fun eyesMatrix( eyeA : PointF , eyeB : PointF , width : Int , height : Int ) : Matrix {
        val src = floatArrayOf( eyeA.x , eyeA.y , eyeB.x , eyeB.y )
        val dst = floatArrayOf( EYE_LEFT_X * width , EYE_Y * height , EYE_RIGHT_X * width , EYE_Y * height )
        return Matrix().apply { setPolyToPoly( src , 0 , dst , 0 , 2 ) }
    }

    private fun boxMatrix( box : Rect , width : Int , height : Int ) : Matrix {
        val boxSide = ( box.width() + box.height() ) / 2f
        val side = BOX_SCALE * boxSide
        val cx = box.exactCenterX()
        val cy = box.exactCenterY() + BOX_SHIFT_DOWN * boxSide
        return Matrix().apply {
            setTranslate( -( cx - side / 2f ) , -( cy - side / 2f ) )
            postScale( width / side , height / side )
        }
    }
}
