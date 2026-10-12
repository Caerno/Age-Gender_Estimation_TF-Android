package com.ml.shubham0204.age_genderdetection

import android.content.Context
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

// How the model runs: GPU delegate, or CPU with a number of threads.
data class RunConfig( val gpu: Boolean , val threads: Int ) {
    override fun toString() = if ( gpu ) "GPU" else "CPU × $threads"
}

// One loaded model with its interpreter ( and GPU delegate, if any ).
class Engine private constructor( private val interpreter: Interpreter , private val delegate: GpuDelegate? ,
                                  val config: RunConfig , val filename: String ) {
    val model = FaceModel( interpreter )

    fun close() {
        interpreter.close()
        delegate?.close()
    }

    companion object {
        private fun load( context: Context , filename: String ) : MappedByteBuffer =
            context.assets.openFd( filename ).use { fd ->
                FileInputStream( fd.fileDescriptor ).use { stream ->
                    stream.channel.map( FileChannel.MapMode.READ_ONLY , fd.startOffset , fd.declaredLength )
                }
            }

        // Throws if the GPU delegate cannot take the model.
        fun create( context: Context , filename: String , config: RunConfig ) : Engine {
            val buffer = load( context , filename )
            if ( !config.gpu ) {
                return Engine( Interpreter( buffer , Interpreter.Options().setNumThreads( config.threads ) ) , null , config , filename )
            }
            val delegate = GpuDelegate( CompatibilityList().bestOptionsForThisDevice )
            try {
                return Engine( Interpreter( buffer , Interpreter.Options().addDelegate( delegate ) ) , delegate , config , filename )
            }
            catch ( e: Exception ) {
                delegate.close()
                throw e
            }
        }
    }
}

// Remembered choices: model file, run configuration ( set by Auto-configure ), series length.
class Settings( context: Context ) {
    private val prefs = context.getSharedPreferences( "settings" , Context.MODE_PRIVATE )

    var model: String?
        get() = prefs.getString( "model" , null )
        set( v ) { prefs.edit().putString( "model" , v ).apply() }

    var config: RunConfig
        get() = RunConfig( prefs.getBoolean( "gpu" , false ) , prefs.getInt( "threads" , 4 ) )
        set( v ) { prefs.edit().putBoolean( "gpu" , v.gpu ).putInt( "threads" , v.threads ).apply() }

    // Report of the last Auto-configure run, null if it was never run.
    var tuneReport: String?
        get() = prefs.getString( "tune_report" , null )
        set( v ) { prefs.edit().putString( "tune_report" , v ).apply() }

    var seriesLength: Int
        get() = prefs.getInt( "series_length" , 12 )
        set( v ) { prefs.edit().putInt( "series_length" , v ).apply() }
}

// Auto-configure: measures every run configuration on the chosen model once and returns the fastest one whose
// answers agree with the CPU reference. Uses a fixed synthetic picture: speed and numeric drift of a delegate
// do not depend on what is in the picture.
object AutoTune {

    suspend fun run( context: Context , filename: String , progress: ( String ) -> Unit ) : Pair<RunConfig, String> =
        withContext( Dispatchers.Default ) {
            val cores = Runtime.getRuntime().availableProcessors()
            val candidates = listOf( 1 , 2 , 4 , 8 ).filter { it <= cores }.map { RunConfig( false , it ) } +
                    ( if ( CompatibilityList().isDelegateSupportedOnThisDevice ) listOf( RunConfig( true , 0 ) ) else emptyList() )
            val report = StringBuilder( "Auto-configure ${SimpleDateFormat( "dd.MM.yyyy HH:mm" , Locale.US ).format( Date() )}, " +
                    "$filename, $cores cores, GPU delegate ${ if ( candidates.any { it.gpu } ) "supported" else "not supported" }\n" )
            var reference: FacePrediction? = null
            val accepted = mutableListOf<Pair<RunConfig, Long>>()
            for ( cfg in candidates ) {
                progress( "Measuring $cfg …" )
                try {
                    val engine = Engine.create( context , filename , cfg )
                    try {
                        val pic = samplePicture( engine.model.inputWidth , engine.model.inputHeight )
                        repeat( 3 ) { engine.model.predict( pic ) }  // warm-up ( GPU: shader compilation )
                        val times = ( 1..10 ).map { engine.model.predict( pic ); engine.model.inferenceTime }.sorted()
                        val p = engine.model.predict( pic )
                        val ref = reference ?: p.also { reference = it }  // the first candidate ( CPU × 1 ) is the reference
                        val dAge = diff( p.age , ref.age )
                        val dSex = diff( p.femaleProb , ref.femaleProb )
                        val agrees = dAge <= 0.5f && dSex <= 0.02f
                        val median = times[ times.size / 2 ]
                        report.append( "$cfg: median $median ms ( ${times.first()}…${times.last()} ), " +
                                "Δage ${"%.3f".format( dAge )}, Δgender ${"%.4f".format( dSex )}" +
                                ( if ( agrees ) "" else " — answers drift from CPU, rejected" ) + "\n" )
                        if ( agrees ) accepted += cfg to median
                    }
                    finally {
                        engine.close()
                    }
                }
                catch ( e: Exception ) {
                    AppLog.e( "Auto-configure: $cfg failed" , e )
                    report.append( "$cfg: failed — ${e.message}\n" )
                }
            }
            val best = accepted.minByOrNull { it.second }?.first ?: RunConfig( false , 4 )
            report.append( "chosen: $best" )
            best to report.toString()
        }

    private fun diff( a: Float? , b: Float? ) = if ( a == null || b == null ) 0f else abs( a - b )

    // Deterministic picture: gradients plus pseudo-random noise, identical on every run.
    private fun samplePicture( width: Int , height: Int ) : Bitmap {
        val pixels = IntArray( width * height )
        var seed = 12345
        for ( y in 0 until height ) for ( x in 0 until width ) {
            seed = seed * 1103515245 + 12345
            val n = ( seed ushr 24 ) and 0x3F
            val r = ( 255 * x / width + n ).coerceIn( 0 , 255 )
            val g = ( 255 * y / height + n ).coerceIn( 0 , 255 )
            val b = ( 128 + n ).coerceIn( 0 , 255 )
            pixels[ y * width + x ] = ( 0xFF shl 24 ) or ( r shl 16 ) or ( g shl 8 ) or b
        }
        return Bitmap.createBitmap( pixels , width , height , Bitmap.Config.ARGB_8888 )
    }
}
