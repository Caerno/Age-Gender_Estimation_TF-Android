package com.ml.shubham0204.age_genderdetection

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.spring
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.exifinterface.media.ExifInterface
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.ml.shubham0204.age_genderdetection.ui.theme.AppTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.io.InputStream
import java.util.concurrent.Executors
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// Screens of the app. The camera takes a series of frames; the final answer is computed over the frames
// that are switched on in Details.
private enum class Screen { HOME , CAMERA , PICK_FACE , RESULT , DETAILS , SESSIONS , COMPARE }

class MainActivity : ComponentActivity() {

    // Eye landmarks are needed to align the crop like UTKFace chips.
    private val faceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode( FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE )
            .setLandmarkMode( FaceDetectorOptions.LANDMARK_MODE_ALL )
            .build() )

    private val scope = CoroutineScope( SupervisorJob() + Dispatchers.Main )
    private lateinit var settings: Settings

    // Every .tflite in assets is offered: a new export dropped into app/src/main/assets/ appears without code changes.
    private val modelFilenames: List<String> by lazy {
        ( assets.list( "" ) ?: emptyArray() ).filter { it.endsWith( ".tflite" ) }.sorted()
    }

    private var engine: Engine? = null
    private val engineInfo = mutableStateOf( "" )
    private val screen = mutableStateOf( Screen.HOME )
    private val busy = mutableStateOf<String?>( null )     // non-null: a blocking progress message
    private val showLogs = mutableStateOf( false )
    private val frames = mutableStateListOf<Frame>()
    private val seriesTitle = mutableStateOf( "" )
    // Current session ( every series / photo is saved at once, see Sessions )
    private var sessionId = ""
    private var sessionSource = ""
    private val label = mutableStateOf<Label?>( null )
    // Photo with several faces waiting for the choice ( scenario "pick a face" )
    private var pendingPhoto: Bitmap? = null
    private val pendingFaces = mutableStateListOf<FaceSquare>()
    private var pendingFaceObjects: List<Face> = emptyList()
    private val compareReport = mutableStateOf( "" )

    // Photos are downscaled to this longest side before detection ( full camera frames are 12+ MP ).
    private val maxImageSide = 2048
    private val raceNames = arrayOf( "White" , "Black" , "Asian" , "Indian" , "Others" )

    override fun onCreate( savedInstanceState: Bundle? ) {
        super.onCreate( savedInstanceState )
        AppLog.init( this )
        settings = Settings( this )
        scope.launch { loadEngine() }
        setContent {
            AppTheme {
                Surface( modifier = Modifier.fillMaxSize() , color = MaterialTheme.colorScheme.background ) {
                    val current by remember { screen }
                    BackHandler( enabled = current != Screen.HOME ) {
                        screen.value = when ( current ) {
                            Screen.DETAILS -> Screen.RESULT
                            Screen.COMPARE -> Screen.SESSIONS
                            else -> Screen.HOME
                        }
                    }
                    when ( current ) {
                        Screen.HOME -> HomeScreen()
                        Screen.CAMERA -> CameraScreen()
                        Screen.PICK_FACE -> PickFaceScreen()
                        Screen.RESULT -> ResultScreen()
                        Screen.DETAILS -> DetailsScreen()
                        Screen.SESSIONS -> SessionsScreen()
                        Screen.COMPARE -> CompareScreen()
                    }
                    BusyDialog()
                    LogsDialog()
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        engine?.close()
        faceDetector.close()
    }

    // ---------- model ----------

    // Loads the remembered model with the remembered run configuration; if the GPU refuses, falls back to CPU × 4.
    private suspend fun loadEngine() = withContext( Dispatchers.Default ) {
        val filename = settings.model?.takeIf { it in modelFilenames } ?: modelFilenames.firstOrNull()
        if ( filename == null ) {
            AppLog.e( "No .tflite files in assets" )
            engineInfo.value = "no model in the app"
            return@withContext
        }
        engine?.close()
        engine = null
        var config = settings.config
        val created = try {
            Engine.create( this@MainActivity , filename , config )
        }
        catch ( e: Exception ) {
            AppLog.e( "Loading $filename with $config failed, falling back to CPU × 4" , e )
            config = RunConfig( false , 4 )
            Engine.create( this@MainActivity , filename , config )
        }
        engine = created
        AppLog.i( "Model $filename, $config; ${created.model.description}" )
        engineInfo.value = "$filename · $config" + ( if ( settings.tuneReport == null ) " · not auto-configured yet" else "" )
    }

    private fun autoConfigure() {
        val filename = engine?.filename ?: return
        scope.launch {
            busy.value = "Auto-configure …"
            try {
                val ( best , report ) = AutoTune.run( this@MainActivity , filename ) { busy.value = it }
                settings.config = best
                settings.tuneReport = report
                AppLog.i( report )
                loadEngine()
                Toast.makeText( this@MainActivity , "Saved: $best" , Toast.LENGTH_LONG ).show()
            }
            catch ( e: Exception ) {
                AppLog.e( "Auto-configure failed" , e )
                Toast.makeText( this@MainActivity , "Auto-configure failed — see Logs" , Toast.LENGTH_LONG ).show()
            }
            finally {
                busy.value = null
            }
        }
    }

    // ---------- one frame: detect, align, predict ----------

    private suspend fun detect( bitmap: Bitmap ) : List<Face> = suspendCancellableCoroutine { cont ->
        faceDetector.process( InputImage.fromBitmap( bitmap , 0 ) )
            .addOnSuccessListener { cont.resume( it ) }
            .addOnFailureListener { cont.resumeWithException( it ) }
    }

    // Every face becomes a stored square; the subject is the largest face ( or the given one ), aligned by the eyes.
    // No face — the model still runs on the central square ( its own "face" head is shown ), but the frame starts
    // excluded from the final answer.
    private suspend fun analyse( bitmap: Bitmap , chosenIndex: Int? = null , known: List<Face>? = null ) : Frame? {
        val model = engine?.model ?: return null
        val faces = known ?: try { detect( bitmap ) } catch ( e: Exception ) { AppLog.e( "Face detection failed" , e ); emptyList() }
        val ordered = faces.sortedByDescending { it.boundingBox.width() * it.boundingBox.height() }
        val squares = withContext( Dispatchers.Default ) { ordered.map { Squares.fromFace( bitmap , it ) } }
        val chosen = if ( ordered.isEmpty() ) -1 else ( chosenIndex ?: 0 ).coerceIn( 0 , ordered.size - 1 )
        val crop = if ( chosen >= 0 ) FaceAligner.align( bitmap , ordered[ chosen ] , model.inputWidth , model.inputHeight )
                   else centerSquare( bitmap , model.inputWidth , model.inputHeight )
        val pred = model.predict( crop )
        return Frame( crop , pred , squares , chosen , model.inferenceTime )
    }

    // Details: give a frame another face of the same frame ( re-made from its stored square ) and re-run the model.
    private fun rechoose( f: Frame , k: Int ) {
        val model = engine?.model ?: return
        scope.launch {
            val crop = withContext( Dispatchers.Default ) { FaceAligner.alignSquare( f.faces[ k ] , model.inputWidth , model.inputHeight ) }
            f.pred = model.predict( crop )
            f.crop = crop
            f.ms = model.inferenceTime
            f.chosen = k
            f.included = true
            saveSession()
        }
    }

    private fun startSession( source: String , title: String , list: List<Frame> ) {
        frames.clear()
        frames.addAll( list )
        sessionId = Sessions.newId()
        sessionSource = source
        label.value = null
        seriesTitle.value = title
        saveSession()
        screen.value = Screen.RESULT
    }

    private fun saveSession() {
        val snapshot = frames.toList()
        val id = sessionId
        val source = sessionSource
        val lab = label.value
        val info = engine?.let { "${it.filename} · ${it.config}" } ?: "?"
        if ( id.isEmpty() || snapshot.isEmpty() ) return
        scope.launch( Dispatchers.IO ) {
            try { Sessions.save( this@MainActivity , id , source , info , snapshot , lab ) }
            catch ( e: Exception ) { AppLog.e( "Saving session $id failed" , e ) }
        }
    }

    private fun centerSquare( image: Bitmap , width: Int , height: Int ) : Bitmap {
        val side = min( image.width , image.height )
        val square = Bitmap.createBitmap( image , ( image.width - side ) / 2 , ( image.height - side ) / 2 , side , side )
        return Bitmap.createScaledBitmap( square , width , height , true )
    }

    // ---------- home ----------

    @Composable
    private fun HomeScreen() {
        val info by remember { engineInfo }
        var showModels by remember { mutableStateOf( false ) }
        val context = LocalContext.current
        val cameraPermission = rememberLauncherForActivityResult( ActivityResultContracts.RequestPermission() ) { granted ->
            if ( granted ) screen.value = Screen.CAMERA
            else Toast.makeText( context , "Camera permission is needed for a series" , Toast.LENGTH_LONG ).show()
        }
        val pickPhoto = rememberLauncherForActivityResult( ActivityResultContracts.GetContent() ) { uri ->
            if ( uri != null ) analysePhoto( uri )
        }
        Column(
            modifier = Modifier.fillMaxSize().padding( 24.dp ).verticalScroll( rememberScrollState() ) ,
            verticalArrangement = Arrangement.spacedBy( 16.dp )
        ) {
            Text( "Age · gender · race" , style = MaterialTheme.typography.headlineSmall )
            Text( info , style = MaterialTheme.typography.bodyMedium )
            Button( modifier = Modifier.fillMaxWidth() , onClick = {
                if ( ContextCompat.checkSelfPermission( context , Manifest.permission.CAMERA ) == PackageManager.PERMISSION_GRANTED )
                    screen.value = Screen.CAMERA
                else cameraPermission.launch( Manifest.permission.CAMERA )
            } ) { Text( "Camera — series of ${settings.seriesLength} frames" ) }
            Button( modifier = Modifier.fillMaxWidth() , onClick = { pickPhoto.launch( "image/*" ) } ) { Text( "Pick a photo" ) }
            OutlinedButton( modifier = Modifier.fillMaxWidth() , onClick = { autoConfigure() } ) { Text( "Auto-configure ( measure and remember )" ) }
            if ( modelFilenames.size > 1 ) {
                OutlinedButton( modifier = Modifier.fillMaxWidth() , onClick = { showModels = !showModels } ) { Text( "Model …" ) }
                if ( showModels ) ModelList { showModels = false }
            }
            OutlinedButton( modifier = Modifier.fillMaxWidth() , onClick = { screen.value = Screen.SESSIONS } ) { Text( "Saved sessions · export · compare models" ) }
            OutlinedButton( modifier = Modifier.fillMaxWidth() , onClick = { showLogs.value = true } ) { Text( "Logs and errors" ) }
            settings.tuneReport?.let {
                Text( "Last auto-configure" , style = MaterialTheme.typography.titleSmall )
                Text( it , style = MaterialTheme.typography.bodySmall , fontFamily = FontFamily.Monospace )
            }
        }
    }

    @Composable
    private fun ModelList( onDone: () -> Unit ) {
        val current = engine?.filename
        Column {
            modelFilenames.forEach { name ->
                Row( verticalAlignment = Alignment.CenterVertically , modifier = Modifier.fillMaxWidth().clickable {
                    settings.model = name
                    AppLog.i( "Model chosen: $name ( run Auto-configure for it )" )
                    scope.launch { loadEngine() }
                    onDone()
                } ) {
                    RadioButton( selected = name == current , onClick = null )
                    Spacer( Modifier.width( 8.dp ) )
                    Text( name , style = MaterialTheme.typography.bodyLarge )
                }
            }
        }
    }

    // ---------- photo from the gallery: a series of one frame ----------

    private fun analysePhoto( uri: Uri ) {
        scope.launch {
            busy.value = "Reading the picture …"
            // A just-taken photo may still be being written when its URI arrives: the first decode fails and a
            // later one succeeds. Retry a few times before giving up; every failure goes to the log.
            var bitmap: Bitmap? = null
            for ( attempt in 1..4 ) {
                bitmap = withContext( Dispatchers.IO ) {
                    try { decodeUpright { contentResolver.openInputStream( uri ) } }
                    catch ( e: Exception ) { AppLog.e( "Reading $uri, attempt $attempt" , e ); null }
                }
                if ( bitmap != null ) break
                AppLog.i( "Reading $uri: attempt $attempt gave no picture" )
                delay( 400L * attempt )
            }
            val picture = bitmap
            if ( picture == null ) {
                busy.value = null
                Toast.makeText( this@MainActivity , "Could not read the picture — see Logs" , Toast.LENGTH_LONG ).show()
                return@launch
            }
            busy.value = "Looking for faces …"
            val faces = try { detect( picture ) } catch ( e: Exception ) { AppLog.e( "Face detection failed" , e ); emptyList() }
            if ( faces.size > 1 ) {
                // several faces: show their squares, the person taps one ( scenario "pick a face" )
                val ordered = faces.sortedByDescending { it.boundingBox.width() * it.boundingBox.height() }
                val squares = withContext( Dispatchers.Default ) { ordered.map { Squares.fromFace( picture , it ) } }
                pendingPhoto = picture
                pendingFaceObjects = ordered
                pendingFaces.clear()
                pendingFaces.addAll( squares )
                busy.value = null
                screen.value = Screen.PICK_FACE
                return@launch
            }
            busy.value = "Analysing …"
            val frame = analyse( picture , known = faces )
            busy.value = null
            if ( frame == null ) return@launch
            startSession( "photo" , "Photo" , listOf( frame ) )
        }
    }

    private fun decodeUpright( open: () -> InputStream? ) : Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        open()?.use { BitmapFactory.decodeStream( it , null , bounds ) }
        if ( bounds.outWidth <= 0 ) return null
        var sample = 1
        while ( max( bounds.outWidth , bounds.outHeight ) / ( sample * 2 ) >= maxImageSide ) sample *= 2
        val bitmap = open()?.use {
            BitmapFactory.decodeStream( it , null , BitmapFactory.Options().apply { inSampleSize = sample } )
        } ?: return null
        val orientation = open()?.use {
            ExifInterface( it ).getAttributeInt( ExifInterface.TAG_ORIENTATION , ExifInterface.ORIENTATION_NORMAL )
        } ?: ExifInterface.ORIENTATION_NORMAL
        val degrees = when ( orientation ) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        return if ( degrees == 0f ) bitmap else rotate( bitmap , degrees )
    }

    private fun rotate( original: Bitmap , degrees: Float ) : Bitmap {
        val matrix = Matrix().apply { preRotate( degrees ) }
        return Bitmap.createBitmap( original , 0 , 0 , original.width , original.height , matrix , true )
    }

    // ---------- camera: a series of frames ----------

    @Composable
    private fun CameraScreen() {
        val context = LocalContext.current
        val lifecycleOwner = LocalLifecycleOwner.current
        var front by remember { mutableStateOf( true ) }
        var collecting by remember { mutableStateOf( false ) }
        val taken = remember { mutableStateListOf<Frame>() }
        val target = settings.seriesLength
        val previewView = remember { PreviewView( context ) }
        val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
        // Shared between the analyzer thread and the UI: one frame in analysis at a time, at most ~3 frames / s.
        val state = remember { object { @Volatile var inFlight = false; @Volatile var lastAt = 0L; @Volatile var on = false } }
        state.on = collecting

        DisposableEffect( front ) {
            val providerFuture = ProcessCameraProvider.getInstance( context )
            providerFuture.addListener( {
                val provider = providerFuture.get()
                val preview = Preview.Builder().build().also { it.setSurfaceProvider( previewView.surfaceProvider ) }
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy( ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST )
                    .setOutputImageFormat( ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888 )
                    .build()
                analysis.setAnalyzer( analysisExecutor ) { image ->
                    val now = System.currentTimeMillis()
                    if ( !state.on || state.inFlight || now - state.lastAt < 300 ) {
                        image.close()
                        return@setAnalyzer
                    }
                    state.inFlight = true
                    state.lastAt = now
                    val bitmap = try {
                        val raw = image.toBitmap()
                        val degrees = image.imageInfo.rotationDegrees.toFloat()
                        if ( degrees == 0f ) raw else rotate( raw , degrees )
                    }
                    catch ( e: Exception ) { AppLog.e( "Camera frame conversion failed" , e ); null }
                    finally { image.close() }
                    if ( bitmap == null ) { state.inFlight = false; return@setAnalyzer }
                    scope.launch {
                        try {
                            val frame = analyse( bitmap )
                            if ( frame != null && state.on && taken.size < target ) {
                                taken.add( frame )
                                if ( taken.size >= target ) {
                                    collecting = false
                                    AppLog.i( "Series done: ${taken.size} frames, ${taken.count { it.detected }} with a face, " +
                                              "mean ${taken.map { it.ms }.average().roundToInt()} ms per frame" )
                                    startSession( if ( front ) "camera-front" else "camera-back" ,
                                                  "Series of ${taken.size} frames" , taken.toList() )
                                }
                            }
                        }
                        catch ( e: Exception ) { AppLog.e( "Frame analysis failed" , e ) }
                        finally { state.inFlight = false }
                    }
                }
                val selector = if ( front ) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
                try {
                    provider.unbindAll()
                    provider.bindToLifecycle( lifecycleOwner , selector , preview , analysis )
                }
                catch ( e: Exception ) { AppLog.e( "Camera bind failed" , e ) }
            } , ContextCompat.getMainExecutor( context ) )
            onDispose {
                try { ProcessCameraProvider.getInstance( context ).get().unbindAll() } catch ( ignored: Exception ) { }
            }
        }

        Column( modifier = Modifier.fillMaxSize() ) {
            Box( modifier = Modifier.weight( 1f ).fillMaxWidth() ) {
                AndroidView( factory = { previewView } , modifier = Modifier.fillMaxSize() )
            }
            Column( modifier = Modifier.fillMaxWidth().padding( 16.dp ) , verticalArrangement = Arrangement.spacedBy( 8.dp ) ) {
                Text( if ( collecting ) "Taking frames: ${taken.size} / $target" else "Look at the camera and press Start" ,
                      style = MaterialTheme.typography.titleMedium )
                Row( horizontalArrangement = Arrangement.spacedBy( 8.dp ) ) {
                    Button( onClick = {
                        taken.clear()
                        collecting = !collecting
                    } ) { Text( if ( collecting ) "Stop" else "Start" ) }
                    OutlinedButton( enabled = !collecting , onClick = { front = !front } ) { Text( if ( front ) "Back camera" else "Front camera" ) }
                    TextButton( onClick = { collecting = false; screen.value = Screen.HOME } ) { Text( "Close" ) }
                }
            }
        }
    }

    // ---------- result and details ----------

    @Composable
    private fun ResultScreen() {
        val s = summarize( frames )   // re-read on every change of Frame.included ( state )
        val title by remember { seriesTitle }
        val shown = frames.firstOrNull { it.included } ?: frames.firstOrNull()
        Column(
            modifier = Modifier.fillMaxSize().padding( 16.dp ).verticalScroll( rememberScrollState() ) ,
            verticalArrangement = Arrangement.spacedBy( 12.dp ) ,
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text( title , style = MaterialTheme.typography.titleLarge )
            shown?.let { Image( bitmap = it.crop.asImageBitmap() , contentDescription = "Model input" , modifier = Modifier.size( 200.dp ) ) }
            Card( modifier = Modifier.fillMaxWidth() ) {
                Column( modifier = Modifier.padding( 16.dp ) , verticalArrangement = Arrangement.spacedBy( 6.dp ) ) {
                    summaryRows( s ).forEach { ( label , value ) -> ResultRow( label , value ) }
                }
            }
            LabelEditor( s.age )
            Row( horizontalArrangement = Arrangement.spacedBy( 8.dp ) ) {
                Button( onClick = { screen.value = Screen.DETAILS } ) { Text( "Details" ) }
                OutlinedButton( onClick = { saveSession(); screen.value = Screen.HOME } ) { Text( "Done" ) }
            }
        }
    }

    private fun summaryRows( s: SeriesSummary ) : List<Pair<String, String>> {
        val rows = mutableListOf<Pair<String, String>>()
        rows += "Frames used" to "${s.used} of ${s.total}"
        if ( s.used == 0 ) {
            rows += "Verdict" to "no face — nothing to estimate"
            return rows
        }
        s.faceProb?.let { rows += "Face ( model )" to pct( it ) }
        s.age?.let { a ->
            rows += "Age" to "%.1f".format( a ) + ( if ( s.used > 1 && s.ageLow != null && s.ageHigh != null )
                "  ( %.1f–%.1f )".format( s.ageLow , s.ageHigh ) else "" )
        }
        s.femaleProb?.let { rows += "Gender" to if ( it >= 0.5f ) "Female ${pct( it )}" else "Male ${pct( 1f - it )}" }
        s.race?.let { r -> rows += "Race" to topRaces( r ) }
        rows += "Model time" to "${s.meanMs} ms per frame"
        return rows
    }

    @Composable
    private fun DetailsScreen() {
        val s = summarize( frames )
        DisposableEffect( Unit ) { onDispose { saveSession() } }
        Column( modifier = Modifier.fillMaxSize().padding( 12.dp ) ) {
            Row( verticalAlignment = Alignment.CenterVertically ) {
                TextButton( onClick = { screen.value = Screen.RESULT } ) { Text( "‹ Result" ) }
                Text( "Used ${s.used} of ${s.total} · age ${s.age?.let { "%.1f".format( it ) } ?: "—"}" ,
                      style = MaterialTheme.typography.titleMedium )
            }
            LazyColumn( verticalArrangement = Arrangement.spacedBy( 8.dp ) ) {
                items( frames ) { f ->
                    Card( modifier = Modifier.fillMaxWidth().clickable { f.included = !f.included } ) {
                        Row( modifier = Modifier.padding( 8.dp ) , verticalAlignment = Alignment.CenterVertically ) {
                            Checkbox( checked = f.included , onCheckedChange = { f.included = it } )
                            Image( bitmap = f.crop.asImageBitmap() , contentDescription = "Frame" , modifier = Modifier.size( 72.dp ) )
                            Spacer( Modifier.width( 12.dp ) )
                            Column {
                                val p = f.pred
                                Text( buildString {
                                    append( p.age?.let { "age %.1f".format( it ) } ?: "age —" )
                                    p.femaleProb?.let { append( " · " + if ( it >= 0.5f ) "F ${pct( it )}" else "M ${pct( 1f - it )}" ) }
                                } , style = MaterialTheme.typography.bodyLarge )
                                p.race?.let { Text( topRaces( it ) , style = MaterialTheme.typography.bodyMedium ) }
                                Text( ( if ( f.detected ) "face found" else "no face found" ) +
                                      ( p.faceProb?.let { " · model face ${pct( it )}" } ?: "" ) + " · ${f.ms} ms" ,
                                      style = MaterialTheme.typography.bodySmall )
                            }
                        }
                        // flags ( scenario "mark junk" ): tap to set, tap again to clear; a flagged frame is excluded
                        Row( modifier = Modifier.horizontalScroll( rememberScrollState() ).padding( horizontal = 8.dp ) ,
                             horizontalArrangement = Arrangement.spacedBy( 6.dp ) ) {
                            FLAGS.forEach { ( key , text ) ->
                                Toggle( text , f.flag == key ) {
                                    f.flag = if ( f.flag == key ) null else key
                                    if ( f.flag != null ) f.included = false
                                }
                            }
                        }
                        // several faces on this frame: pick another one
                        if ( f.faces.size > 1 ) {
                            Row( modifier = Modifier.horizontalScroll( rememberScrollState() ).padding( 8.dp ) ,
                                 horizontalArrangement = Arrangement.spacedBy( 6.dp ) ) {
                                f.faces.forEachIndexed { k , sq ->
                                    Image( bitmap = sq.square.asImageBitmap() , contentDescription = "Face ${k + 1}" ,
                                           modifier = Modifier.size( 56.dp )
                                               .border( if ( k == f.chosen ) 3.dp else 0.dp , MaterialTheme.colorScheme.primary )
                                               .clickable { if ( k != f.chosen ) rechoose( f , k ) } )
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    @Composable
    private fun ResultRow( label: String , value: String ) {
        Row( modifier = Modifier.fillMaxWidth() , horizontalArrangement = Arrangement.SpaceBetween ) {
            Text( label , style = MaterialTheme.typography.bodyMedium )
            Spacer( Modifier.width( 12.dp ) )
            Text( value , style = MaterialTheme.typography.bodyLarge )
        }
    }

    private fun topRaces( r: FloatArray ) : String {
        val order = r.indices.sortedByDescending { r[ it ] }
        return order.take( 2 ).joinToString { "${raceNames.getOrElse( it ) { "#$it" }} ${pct( r[ it ] )}" }
    }

    private fun pct( x: Float ) = "${( 100 * x ).roundToInt()}%"

    // ---------- pick a face ( photo with several faces ) ----------

    @Composable
    private fun PickFaceScreen() {
        Column( modifier = Modifier.fillMaxSize().padding( 16.dp ).verticalScroll( rememberScrollState() ) ,
                verticalArrangement = Arrangement.spacedBy( 12.dp ) ) {
            Text( "${pendingFaces.size} faces — tap the one to estimate" , style = MaterialTheme.typography.titleLarge )
            pendingFaces.chunked( 2 ).forEachIndexed { row , pair ->
                Row( horizontalArrangement = Arrangement.spacedBy( 12.dp ) ) {
                    pair.forEachIndexed { col , sq ->
                        val k = row * 2 + col
                        Image( bitmap = sq.square.asImageBitmap() , contentDescription = "Face ${k + 1}" ,
                               modifier = Modifier.size( 150.dp ).clickable { pickFace( k ) } )
                    }
                }
            }
            TextButton( onClick = { screen.value = Screen.HOME } ) { Text( "Cancel" ) }
        }
    }

    private fun pickFace( k: Int ) {
        val picture = pendingPhoto ?: return
        scope.launch {
            busy.value = "Analysing …"
            val frame = analyse( picture , chosenIndex = k , known = pendingFaceObjects )
            busy.value = null
            pendingPhoto = null
            if ( frame != null ) startSession( "photo" , "Photo · face ${k + 1} of ${pendingFaces.size}" , listOf( frame ) )
        }
    }

    // ---------- label: what the person says is true ----------

    @OptIn( ExperimentalMaterial3Api::class )
    @Composable
    private fun LabelEditor( modelAge: Float? ) {
        val current by remember { label }
        var age by remember( sessionId ) { mutableStateOf( current?.age ) }
        var female by remember( sessionId ) { mutableStateOf( current?.female ) }
        var race by remember( sessionId ) { mutableStateOf( current?.race ) }
        var who by remember( sessionId ) { mutableStateOf( current?.who ?: "" ) }
        val start = ( modelAge ?: 30f ).roundToInt()
        Card( modifier = Modifier.fillMaxWidth() ) {
            Column( modifier = Modifier.padding( 16.dp ) , verticalArrangement = Arrangement.spacedBy( 12.dp ) ) {
                Text( "True values ( optional )" , style = MaterialTheme.typography.titleMedium )
                Row( verticalAlignment = Alignment.CenterVertically ) {
                    Column( modifier = Modifier.weight( 1f ) ) {
                        Text( "Age" , style = MaterialTheme.typography.bodyMedium )
                        Text( age?.toString() ?: "$start ?" , style = MaterialTheme.typography.displayMedium )
                        if ( age != null ) TextButton( onClick = { age = null } ) { Text( "clear" ) }
                    }
                    AgeJog { d -> age = ( ( age ?: start ) + d ).coerceIn( 0 , 116 ) }
                }
                Row( horizontalArrangement = Arrangement.spacedBy( 12.dp ) , verticalAlignment = Alignment.CenterVertically ) {
                    Text( "Gender" , style = MaterialTheme.typography.bodyMedium )
                    Toggle( "\u2640" , female == true , big = true ) { female = if ( female == true ) null else true }
                    Toggle( "\u2642" , female == false , big = true ) { female = if ( female == false ) null else false }
                }
                Text( "Race" , style = MaterialTheme.typography.bodyMedium )
                Row( modifier = Modifier.horizontalScroll( rememberScrollState() ) , horizontalArrangement = Arrangement.spacedBy( 6.dp ) ) {
                    raceNames.forEachIndexed { k , name -> Toggle( name , race == k ) { race = if ( race == k ) null else k } }
                }
                OutlinedTextField( value = who , onValueChange = { who = it } , singleLine = true ,
                                   label = { Text( "Who ( optional )" ) } , modifier = Modifier.fillMaxWidth() )
                Button( onClick = {
                    val l = Label( age , female , race , who )
                    label.value = if ( l.isEmpty() ) null else l
                    saveSession()
                    AppLog.i( "Label for $sessionId: ${l.toJson()}" )
                    Toast.makeText( this@MainActivity , "Saved" , Toast.LENGTH_SHORT ).show()
                } ) { Text( "Save true values" ) }
            }
        }
    }

    // Springy age slider: drag up to raise, down to lower — the further, the faster; released, it springs back to
    // the centre. "+" above and "−" below change by one.
    @Composable
    private fun AgeJog( onDelta: ( Int ) -> Unit ) {
        val travel = with( LocalDensity.current ) { 60.dp.toPx() }
        val offset = remember { Animatable( 0f ) }
        val jogScope = rememberCoroutineScope()
        val latestDelta by rememberUpdatedState( onDelta )   // the ticker outlives recompositions — always call the current one
        LaunchedEffect( Unit ) {
            var acc = 0f
            while ( true ) {
                delay( 50 )
                val v = -offset.value / travel          // −1 … 1, up is positive
                acc += v * abs( v ) * 25f * 0.05f      // up to 25 years / s at full travel, gentle near the centre
                val whole = acc.toInt()
                if ( whole != 0 ) { latestDelta( whole ); acc -= whole }
            }
        }
        Column( horizontalAlignment = Alignment.CenterHorizontally ) {
            FilledTonalButton( onClick = { onDelta( 1 ) } ) { Text( "+" , fontSize = 20.sp ) }
            Box(
                modifier = Modifier.width( 44.dp ).height( 140.dp )
                    .background( MaterialTheme.colorScheme.surfaceVariant , RoundedCornerShape( 22.dp ) )
                    .pointerInput( Unit ) {
                        detectVerticalDragGestures(
                            onDragEnd = { jogScope.launch { offset.animateTo( 0f , spring( dampingRatio = 0.5f ) ) } } ,
                            onDragCancel = { jogScope.launch { offset.animateTo( 0f , spring( dampingRatio = 0.5f ) ) } }
                        ) { change , dy ->
                            change.consume()
                            jogScope.launch { offset.snapTo( ( offset.value + dy ).coerceIn( -travel , travel ) ) }
                        }
                    } ,
                contentAlignment = Alignment.Center
            ) {
                Box( modifier = Modifier
                    .offset { IntOffset( 0 , offset.value.roundToInt() ) }
                    .size( 36.dp )
                    .background( MaterialTheme.colorScheme.primary , RoundedCornerShape( 18.dp ) ) )
            }
            FilledTonalButton( onClick = { onDelta( -1 ) } ) { Text( "\u2212" , fontSize = 20.sp ) }
        }
    }

    @Composable
    private fun Toggle( text: String , on: Boolean , big: Boolean = false , onClick: () -> Unit ) {
        val size = if ( big ) 26.sp else 14.sp
        if ( on ) Button( onClick = onClick ) { Text( text , fontSize = size ) }
        else OutlinedButton( onClick = onClick ) { Text( text , fontSize = size ) }
    }

    // ---------- saved sessions, export, comparison of models ----------

    @Composable
    private fun SessionsScreen() {
        var list by remember { mutableStateOf( Sessions.list( this@MainActivity ) ) }
        Column( modifier = Modifier.fillMaxSize().padding( 12.dp ) , verticalArrangement = Arrangement.spacedBy( 8.dp ) ) {
            Row( horizontalArrangement = Arrangement.spacedBy( 8.dp ) ) {
                TextButton( onClick = { screen.value = Screen.HOME } ) { Text( "‹ Home" ) }
                Button( enabled = list.isNotEmpty() , onClick = { exportAll() } ) { Text( "Export all" ) }
                OutlinedButton( enabled = list.isNotEmpty() , onClick = { screen.value = Screen.COMPARE; compareModels() } ) { Text( "Compare models" ) }
            }
            Text( "${list.size} sessions, ${list.count { it.label != null }} with true values" , style = MaterialTheme.typography.titleMedium )
            LazyColumn( verticalArrangement = Arrangement.spacedBy( 6.dp ) ) {
                items( list ) { st ->
                    Card( modifier = Modifier.fillMaxWidth() ) {
                        Row( modifier = Modifier.padding( 12.dp ) , verticalAlignment = Alignment.CenterVertically ) {
                            Column( modifier = Modifier.weight( 1f ) ) {
                                Text( "${st.id} · ${st.json.optString( "source" )} · ${st.frameCount} frames" , style = MaterialTheme.typography.bodyLarge )
                                Text( st.label?.let { l -> listOfNotNull( l.who , l.age?.let { "age $it" } ,
                                        l.female?.let { if ( it ) "\u2640" else "\u2642" } , l.race?.let { raceNames[ it ] } ).joinToString( " · " ) }
                                      ?: "no true values" , style = MaterialTheme.typography.bodyMedium )
                            }
                            TextButton( onClick = { openSession( st ) } ) { Text( "Open" ) }
                            TextButton( onClick = {
                                Sessions.delete( st )
                                AppLog.i( "Session ${st.id} deleted" )
                                list = Sessions.list( this@MainActivity )
                            } ) { Text( "Delete" ) }
                        }
                    }
                }
            }
        }
    }

    private fun openSession( st: Sessions.Stored ) {
        scope.launch {
            busy.value = "Loading ${st.id} …"
            val loaded = try { withContext( Dispatchers.IO ) { Sessions.load( st ) } } catch ( e: Exception ) { AppLog.e( "Loading ${st.id} failed" , e ); null }
            busy.value = null
            if ( loaded == null ) return@launch
            frames.clear()
            frames.addAll( loaded )
            sessionId = st.id
            sessionSource = st.json.optString( "source" )
            label.value = st.label
            seriesTitle.value = "${st.id} · ${sessionSource}"
            screen.value = Screen.RESULT
        }
    }

    private fun exportAll() {
        scope.launch {
            busy.value = "Packing …"
            try {
                val zip = withContext( Dispatchers.IO ) { Sessions.exportZip( this@MainActivity ) }
                AppLog.i( "Export: ${zip.name}, ${zip.length() / 1024} KB" )
                val uri = FileProvider.getUriForFile( this@MainActivity , packageName , zip )
                startActivity( Intent.createChooser( Intent( Intent.ACTION_SEND ).apply {
                    type = "application/zip"
                    putExtra( Intent.EXTRA_STREAM , uri )
                    addFlags( Intent.FLAG_GRANT_READ_URI_PERMISSION )
                } , "Export sessions" ) )
            }
            catch ( e: Exception ) {
                AppLog.e( "Export failed" , e )
                Toast.makeText( this@MainActivity , "Export failed — see Logs" , Toast.LENGTH_LONG ).show()
            }
            finally { busy.value = null }
        }
    }

    // Every model in the app on every saved session ( the stored model inputs of the included frames ). With true
    // values: per-session median age vs the true age, gender and race hits. Without: how far models are from each other.
    private fun compareModels() {
        compareReport.value = ""
        scope.launch {
            busy.value = "Comparing models …"
            val report = withContext( Dispatchers.Default ) {
                val sb = StringBuilder()
                val sessions = Sessions.list( this@MainActivity )
                val perModel = mutableMapOf<String, Map<String, Float>>()   // model → session id → median age
                for ( name in modelFilenames ) {
                    busy.value = "Comparing: $name …"
                    val eng = try { Engine.create( this@MainActivity , name , RunConfig( false , settings.config.threads.coerceAtLeast( 1 ) ) ) }
                              catch ( e: Exception ) { AppLog.e( "Compare: cannot load $name" , e ); sb.append( "$name: cannot load — ${e.message}\n" ); continue }
                    var nAge = 0; var errAge = 0.0; var nSex = 0; var hitSex = 0; var nRace = 0; var hitRace = 0; var ms = 0L; var nFrames = 0
                    val medians = mutableMapOf<String, Float>()
                    try {
                        for ( st in sessions ) {
                            val fr = try { Sessions.load( st ) } catch ( e: Exception ) { continue }
                            val used = fr.filter { it.included }
                            if ( used.isEmpty() ) continue
                            val preds = used.map { val p = eng.model.predict( it.crop ); ms += eng.model.inferenceTime; nFrames++; p }
                            val ages = preds.mapNotNull { it.age }.sorted()
                            val med = if ( ages.isEmpty() ) null else ages[ ages.size / 2 ]
                            med?.let { medians[ st.id ] = it }
                            val l = st.label ?: continue
                            if ( l.age != null && med != null ) { nAge++; errAge += abs( med - l.age ) }
                            val pf = preds.mapNotNull { it.femaleProb }.takeIf { it.isNotEmpty() }?.average()
                            if ( l.female != null && pf != null ) { nSex++; if ( ( pf >= 0.5 ) == l.female ) hitSex++ }
                            val races = preds.mapNotNull { it.race }
                            if ( l.race != null && races.isNotEmpty() ) {
                                nRace++
                                val mean = FloatArray( races[ 0 ].size ) { k -> races.map { it[ k ] }.average().toFloat() }
                                if ( mean.indices.maxByOrNull { mean[ it ] } == l.race ) hitRace++
                            }
                        }
                    }
                    finally { eng.close() }
                    perModel[ name ] = medians
                    sb.append( "$name\n" )
                    sb.append( "  age MAE ${ if ( nAge > 0 ) "%.2f".format( errAge / nAge ) else "—" } ( $nAge sessions with true age )\n" )
                    sb.append( "  gender ${ if ( nSex > 0 ) "$hitSex / $nSex" else "—" } · race ${ if ( nRace > 0 ) "$hitRace / $nRace" else "—" }\n" )
                    sb.append( "  ${ if ( nFrames > 0 ) ms / nFrames else 0 } ms per frame on CPU, $nFrames frames\n" )
                }
                val names = perModel.keys.toList()
                for ( a in names.indices ) for ( b in a + 1 until names.size ) {
                    val common = perModel[ names[ a ] ]!!.keys intersect perModel[ names[ b ] ]!!.keys
                    if ( common.isEmpty() ) continue
                    val d = common.map { abs( perModel[ names[ a ] ]!![ it ]!! - perModel[ names[ b ] ]!![ it ]!! ) }.average()
                    sb.append( "${names[ a ]} vs ${names[ b ]}: mean |Δ age| %.2f over ${common.size} sessions\n".format( d ) )
                }
                sb.toString()
            }
            AppLog.i( "Compare models:\n$report" )
            compareReport.value = report
            busy.value = null
        }
    }

    @Composable
    private fun CompareScreen() {
        val report by remember { compareReport }
        Column( modifier = Modifier.fillMaxSize().padding( 12.dp ).verticalScroll( rememberScrollState() ) ,
                verticalArrangement = Arrangement.spacedBy( 8.dp ) ) {
            TextButton( onClick = { screen.value = Screen.SESSIONS } ) { Text( "‹ Sessions" ) }
            Text( "Models on saved sessions" , style = MaterialTheme.typography.titleLarge )
            SelectionContainer { Text( report.ifEmpty { "…" } , fontFamily = FontFamily.Monospace , fontSize = 12.sp ) }
        }
    }

    // ---------- dialogs ----------

    @Composable
    private fun BusyDialog() {
        val message by remember { busy }
        val text = message ?: return
        Dialog( onDismissRequest = { } ) {
            Card {
                Row( modifier = Modifier.padding( 24.dp ) , verticalAlignment = Alignment.CenterVertically ) {
                    CircularProgressIndicator()
                    Spacer( Modifier.width( 16.dp ) )
                    Text( text , style = MaterialTheme.typography.bodyLarge )
                }
            }
        }
    }

    @Composable
    private fun LogsDialog() {
        var open by remember { showLogs }
        if ( !open ) return
        val text by remember { AppLog.text }
        val clipboard = LocalClipboardManager.current
        Dialog( onDismissRequest = { open = false } ) {
            Card( modifier = Modifier.fillMaxWidth().height( 560.dp ) ) {
                Column( modifier = Modifier.padding( 12.dp ) ) {
                    Row( horizontalArrangement = Arrangement.spacedBy( 8.dp ) ) {
                        Button( onClick = {
                            clipboard.setText( AnnotatedString( text ) )
                            Toast.makeText( this@MainActivity , "Log copied" , Toast.LENGTH_SHORT ).show()
                        } ) { Text( "Copy all" ) }
                        OutlinedButton( onClick = { AppLog.clear() } ) { Text( "Clear" ) }
                        TextButton( onClick = { open = false } ) { Text( "Close" ) }
                    }
                    Spacer( Modifier.height( 8.dp ) )
                    SelectionContainer( modifier = Modifier.weight( 1f ).verticalScroll( rememberScrollState() ) ) {
                        Text( text.ifEmpty { "( empty )" } , fontFamily = FontFamily.Monospace , fontSize = 11.sp )
                    }
                }
            }
        }
    }
}
