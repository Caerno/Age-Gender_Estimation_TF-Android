package com.ml.shubham0204.age_genderdetection

import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

// Result of one pass. Any field the model does not export is null.
// race order is UTKFace: White, Black, Asian, Indian, Others
class FacePrediction(
    val age : Float? ,
    val femaleProb : Float? ,
    val race : FloatArray? ,
    val faceProb : Float?
)

// Helper class for the single EfficientNetB0 model with several heads.
// Contract with the training side ( see FORK.md ):
//   signature "serving_default"
//   input  "image"  -> [ 1 , H , W , 3 ] float32, RGB pixels 0..255 ( B0 normalizes inside )
//   output "age"    -> [ 1 , 1 ] years ( DLDL expectation computed inside the graph )
//   output "gender" -> [ 1 , 1 ] P(female)
//   output "race"   -> [ 1 , 5 ] softmax
//   output "face"   -> [ 1 , 1 ] P(this is a face)
// Outputs are looked up by name: tensor order in .tflite is not guaranteed to match Keras.
// Input size and the set of outputs are read from the file, so a new export drops in without code changes.
class FaceModel( private val interpreter : Interpreter ) {

    private val signature = interpreter.signatureKeys.let { if ( "serving_default" in it ) "serving_default" else it.first() }
    private val inputName = interpreter.getSignatureInputs( signature ).let { if ( "image" in it ) "image" else it.first() }
    private val inputTensor = interpreter.getInputTensorFromSignature( inputName , signature )
    private val outputNames = interpreter.getSignatureOutputs( signature ).toSet()

    // [ 1 , H , W , 3 ]
    val inputHeight = inputTensor.shape()[ 1 ]
    val inputWidth = inputTensor.shape()[ 2 ]

    // Time taken by the model ( in milliseconds ) to perform the inference.
    var inferenceTime : Long = 0

    // Human-readable description of what the file exports, shown after initialization.
    val description : String
        get() = "$signature: $inputName ${inputTensor.shape().contentToString()} ${inputTensor.dataType()} → " +
                outputNames.sorted().joinToString { "$it ${interpreter.getOutputTensorFromSignature( it , signature ).shape().contentToString()}" }

    // Given an aligned face crop of size inputWidth × inputHeight, return all heads in one inference.
    // Note: This is a suspended function, and will run within a CoroutineScope.
    suspend fun predict( image : Bitmap ) = withContext( Dispatchers.Default ) {
        val start = System.currentTimeMillis()
        // Raw float32 buffers: any output shape ( [ 1 ] , [ 1 , 1 ] , ... ) is read as a flat array.
        val outputs = outputNames
            .filter { interpreter.getOutputTensorFromSignature( it , signature ).dataType() == DataType.FLOAT32 }
            .associateWith {
                val bytes = interpreter.getOutputTensorFromSignature( it , signature ).numBytes()
                ByteBuffer.allocateDirect( bytes ).order( ByteOrder.nativeOrder() )
            }
        interpreter.runSignature( mapOf( inputName to toInputBuffer( image ) ) , outputs , signature )
        val values = outputs.mapValues { ( _ , buffer ) ->
            buffer.rewind()
            FloatArray( buffer.capacity() / 4 ).also { buffer.asFloatBuffer().get( it ) }
        }
        inferenceTime = System.currentTimeMillis() - start
        return@withContext FacePrediction(
            age = values[ "age" ]?.firstOrNull() ,
            femaleProb = values[ "gender" ]?.firstOrNull() ,
            race = values[ "race" ] ,
            faceProb = values[ "face" ]?.firstOrNull()
        )
    }

    // RGB pixels 0..255, without scaling: float32 or uint8, as the input tensor demands.
    private fun toInputBuffer( image : Bitmap ) : ByteBuffer {
        val bitmap = if ( image.width == inputWidth && image.height == inputHeight ) image
                     else Bitmap.createScaledBitmap( image , inputWidth , inputHeight , true )
        val pixels = IntArray( inputWidth * inputHeight )
        bitmap.getPixels( pixels , 0 , inputWidth , 0 , 0 , inputWidth , inputHeight )
        val isFloat = inputTensor.dataType() == DataType.FLOAT32
        val buffer = ByteBuffer.allocateDirect( pixels.size * 3 * ( if ( isFloat ) 4 else 1 ) ).order( ByteOrder.nativeOrder() )
        for ( p in pixels ) {
            val r = ( p shr 16 ) and 0xFF
            val g = ( p shr 8 ) and 0xFF
            val b = p and 0xFF
            if ( isFloat ) {
                buffer.putFloat( r.toFloat() ); buffer.putFloat( g.toFloat() ); buffer.putFloat( b.toFloat() )
            } else {
                buffer.put( r.toByte() ); buffer.put( g.toByte() ); buffer.put( b.toByte() )
            }
        }
        buffer.rewind()
        return buffer
    }
}
