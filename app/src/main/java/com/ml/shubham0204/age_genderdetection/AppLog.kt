package com.ml.shubham0204.age_genderdetection

import android.content.Context
import android.util.Log
import androidx.compose.runtime.mutableStateOf
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

// In-app log: settings, timings, errors and crashes in one text that can be copied from the Logs window.
// Kept in memory ( last 1000 lines ) and appended to files/app.log, so a crash of the previous run is visible too.
object AppLog {
    private const val TAG = "utkface"
    private const val MAX_LINES = 1000
    private val lines = ArrayDeque<String>()
    private var file: File? = null
    private val fmt = SimpleDateFormat( "dd.MM HH:mm:ss.SSS" , Locale.US )
    val text = mutableStateOf( "" )

    fun init( context: Context ) {
        val f = File( context.filesDir , "app.log" )
        file = f
        if ( f.exists() ) {
            f.readLines().takeLast( 300 ).forEach { push( it ) }
            if ( f.length() > 512_000 ) f.writeText( lines.joinToString( "\n" , postfix = "\n" ) )
        }
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread , t ->
            e( "CRASH in thread ${thread.name}" , t )
            previous?.uncaughtException( thread , t )
        }
        i( "---- app start ----" )
    }

    fun i( msg: String ) = add( "I" , msg , null )

    fun e( msg: String , t: Throwable? = null ) = add( "E" , msg , t )

    @Synchronized
    private fun add( level: String , msg: String , t: Throwable? ) {
        if ( level == "E" ) Log.e( TAG , msg , t ) else Log.i( TAG , msg )
        val trace = t?.let { "\n" + it.stackTraceToString().lines().take( 25 ).joinToString( "\n" ) } ?: ""
        val line = "${fmt.format( Date() )} $level $msg$trace"
        push( line )
        try { file?.appendText( line + "\n" ) } catch ( ignored: Exception ) { }
    }

    private fun push( line: String ) {
        lines.addLast( line )
        while ( lines.size > MAX_LINES ) lines.removeFirst()
        text.value = lines.joinToString( "\n" )
    }

    @Synchronized
    fun clear() {
        lines.clear()
        text.value = ""
        try { file?.writeText( "" ) } catch ( ignored: Exception ) { }
    }
}
