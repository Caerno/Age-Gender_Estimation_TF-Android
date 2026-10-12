package com.ml.shubham0204.age_genderdetection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.Rect
import android.graphics.Shader
import android.os.Build
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// One face found on a frame, kept for later: a square twice the face box ( ×2 width and height, same centre ),
// what lies outside the frame filled by repeating the edge pixels. Eyes are in the square's own pixels, so the
// model crop can be re-made from the square alone ( FaceAligner.alignSquare ).
class FaceSquare( val square: Bitmap , val box: Rect , val eyes: List<PointF>? )

object Squares {
    private const val MAX_SIDE = 512   // the face is half of the square: ≥ 256 px of face, more than the 224 model input

    fun fromFace( frame: Bitmap , face: Face ) : FaceSquare {
        val box = face.boundingBox
        val side = 2f * max( box.width() , box.height() )
        val left = box.exactCenterX() - side / 2f
        val top = box.exactCenterY() - side / 2f
        val out = min( MAX_SIDE , side.roundToInt().coerceAtLeast( 1 ) )
        val scale = out / side
        val matrix = Matrix().apply {
            setTranslate( -left , -top )
            postScale( scale , scale )
        }
        val paint = Paint( Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG ).apply {
            // CLAMP repeats the edge pixel outside the frame — "the last colour there is"
            shader = BitmapShader( frame , Shader.TileMode.CLAMP , Shader.TileMode.CLAMP ).apply { setLocalMatrix( matrix ) }
        }
        val square = Bitmap.createBitmap( out , out , Bitmap.Config.ARGB_8888 )
        Canvas( square ).drawRect( 0f , 0f , out.toFloat() , out.toFloat() , paint )
        val eyes = listOfNotNull( face.getLandmark( FaceLandmark.LEFT_EYE )?.position ,
                                  face.getLandmark( FaceLandmark.RIGHT_EYE )?.position )
            .takeIf { it.size == 2 }
            ?.map { PointF( ( it.x - left ) * scale , ( it.y - top ) * scale ) }
        return FaceSquare( square , box , eyes )
    }
}

// Label the person typed in: all fields optional.
class Label( val age: Int? , val female: Boolean? , val race: Int? , val who: String? ) {
    fun isEmpty() = age == null && female == null && race == null && who.isNullOrBlank()
    fun toJson() = JSONObject().apply {
        put( "age" , age ?: JSONObject.NULL )
        put( "gender" , when ( female ) { true -> "F" ; false -> "M" ; null -> JSONObject.NULL } )
        put( "race" , race ?: JSONObject.NULL )
        put( "who" , who?.takeIf { it.isNotBlank() } ?: JSONObject.NULL )
    }
    companion object {
        fun fromJson( o: JSONObject? ) : Label? = o?.let {
            Label( if ( it.isNull( "age" ) ) null else it.getInt( "age" ) ,
                   when ( it.optString( "gender" ) ) { "F" -> true ; "M" -> false ; else -> null } ,
                   if ( it.isNull( "race" ) ) null else it.getInt( "race" ) ,
                   if ( it.isNull( "who" ) ) null else it.getString( "who" ) )
        }
    }
}

// Frame flags for scenario "mark junk"
val FLAGS = listOf( "not_face" to "not a face" , "blur" to "blurred" , "other" to "other person" , "occluded" to "face covered" )

// A saved session = folder files/captures/<id>/ : squares f<NN>_<k>.jpg, model inputs m<NN>.png, session.json.
object Sessions {
    fun root( context: Context ) = File( context.filesDir , "captures" ).apply { mkdirs() }

    fun newId() : String = SimpleDateFormat( "yyyyMMdd-HHmmss" , Locale.US ).format( Date() )

    // Writes the bitmaps ( once ) and the JSON ( every call ).
    fun save( context: Context , id: String , source: String , modelInfo: String , frames: List<Frame> , label: Label? ) {
        val dir = File( root( context ) , id ).apply { mkdirs() }
        val arr = JSONArray()
        frames.forEachIndexed { n , f ->
            val nn = "%02d".format( n )
            val modelFile = File( dir , "m$nn.png" )
            // rewritten every time: the subject face of a frame can be changed in Details
            FileOutputStream( modelFile ).use { f.crop.compress( Bitmap.CompressFormat.PNG , 100 , it ) }
            val faces = JSONArray()
            f.faces.forEachIndexed { k , sq ->
                val file = File( dir , "f${nn}_$k.jpg" )
                if ( !file.exists() ) FileOutputStream( file ).use { sq.square.compress( Bitmap.CompressFormat.JPEG , 95 , it ) }
                faces.put( JSONObject().apply {
                    put( "square" , file.name )
                    put( "box" , JSONArray( listOf( sq.box.left , sq.box.top , sq.box.right , sq.box.bottom ) ) )
                    put( "eyes" , sq.eyes?.let { e -> JSONArray( e.map { JSONArray( listOf( it.x.toDouble() , it.y.toDouble() ) ) } ) } ?: JSONObject.NULL )
                } )
            }
            arr.put( JSONObject().apply {
                put( "model_input" , modelFile.name )
                put( "faces" , faces )
                put( "chosen_face" , f.chosen )
                put( "included" , f.included )
                put( "flag" , f.flag ?: JSONObject.NULL )
                put( "ms" , f.ms )
                put( "pred" , predJson( f.pred ) )
            } )
        }
        val json = JSONObject().apply {
            put( "id" , id )
            put( "source" , source )
            put( "model" , modelInfo )
            put( "device" , "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}" )
            put( "label" , label?.toJson() ?: JSONObject.NULL )
            put( "frames" , arr )
        }
        File( dir , "session.json" ).writeText( json.toString( 1 ) )
    }

    private fun predJson( p: FacePrediction ) = JSONObject().apply {
        put( "age" , p.age?.toDouble() ?: JSONObject.NULL )
        put( "female" , p.femaleProb?.toDouble() ?: JSONObject.NULL )
        put( "face" , p.faceProb?.toDouble() ?: JSONObject.NULL )
        put( "race" , p.race?.let { r -> JSONArray( r.map { it.toDouble() } ) } ?: JSONObject.NULL )
    }

    class Stored( val id: String , val dir: File , val json: JSONObject ) {
        val label get() = Label.fromJson( json.optJSONObject( "label" ) )
        val frameCount get() = json.getJSONArray( "frames" ).length()
    }

    fun list( context: Context ) : List<Stored> =
        ( root( context ).listFiles() ?: emptyArray() )
            .filter { File( it , "session.json" ).exists() }
            .sortedByDescending { it.name }
            .mapNotNull { dir -> try { Stored( dir.name , dir , JSONObject( File( dir , "session.json" ).readText() ) ) } catch ( e: Exception ) { AppLog.e( "Bad session ${dir.name}" , e ); null } }

    // Loads a session back into frames ( model inputs and squares from disk ).
    fun load( s: Stored ) : List<Frame> {
        val arr = s.json.getJSONArray( "frames" )
        return ( 0 until arr.length() ).map { i ->
            val o = arr.getJSONObject( i )
            val crop = BitmapFactory.decodeFile( File( s.dir , o.getString( "model_input" ) ).path )
            val facesArr = o.getJSONArray( "faces" )
            val faces = ( 0 until facesArr.length() ).map { k ->
                val fo = facesArr.getJSONObject( k )
                val b = fo.getJSONArray( "box" )
                val eyes = if ( fo.isNull( "eyes" ) ) null else fo.getJSONArray( "eyes" ).let { e ->
                    ( 0 until e.length() ).map { j -> e.getJSONArray( j ).let { PointF( it.getDouble( 0 ).toFloat() , it.getDouble( 1 ).toFloat() ) } } }
                FaceSquare( BitmapFactory.decodeFile( File( s.dir , fo.getString( "square" ) ).path ) ,
                            Rect( b.getInt( 0 ) , b.getInt( 1 ) , b.getInt( 2 ) , b.getInt( 3 ) ) , eyes )
            }
            val p = o.getJSONObject( "pred" )
            fun f( key: String ) = if ( p.isNull( key ) ) null else p.getDouble( key ).toFloat()
            val race = if ( p.isNull( "race" ) ) null else p.getJSONArray( "race" ).let { r -> FloatArray( r.length() ) { r.getDouble( it ).toFloat() } }
            Frame( crop , FacePrediction( f( "age" ) , f( "female" ) , race , f( "face" ) ) , faces , o.getInt( "chosen_face" ) , o.getLong( "ms" ) ).apply {
                included = o.getBoolean( "included" )
                flag = if ( o.isNull( "flag" ) ) null else o.getString( "flag" )
            }
        }
    }

    fun delete( s: Stored ) = s.dir.deleteRecursively()

    // All sessions into one zip in the cache ( shared via the system "Share" sheet ).
    fun exportZip( context: Context ) : File {
        val out = File( context.cacheDir , "export" ).apply { mkdirs() }.let { File( it , "utkface-captures-${newId()}.zip" ) }
        ZipOutputStream( FileOutputStream( out ) ).use { zip ->
            root( context ).walkTopDown().filter { it.isFile }.forEach { file ->
                zip.putNextEntry( ZipEntry( "captures/" + file.relativeTo( root( context ) ).path ) )
                file.inputStream().use { it.copyTo( zip ) }
                zip.closeEntry()
            }
        }
        return out
    }
}
