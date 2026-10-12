package com.ml.shubham0204.age_genderdetection

import android.graphics.Bitmap
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

// One analysed frame of a series: every face found ( as a stored square ), which one is the subject, the crop exactly
// as the model saw it and the model's answers. Frames where the detector found no face start excluded; any frame can
// be switched in or out, flagged, or given another face of the same frame on the Details screen.
class Frame( crop: Bitmap , pred: FacePrediction , val faces: List<FaceSquare> , chosen: Int , ms: Long ) {
    var crop by mutableStateOf( crop )
    var pred by mutableStateOf( pred )
    var chosen by mutableStateOf( chosen )      // index in faces, -1 = no face found ( central square was used )
    var ms by mutableStateOf( ms )
    var included by mutableStateOf( chosen >= 0 )
    var flag by mutableStateOf<String?>( null ) // one of FLAGS keys, or null
    val detected get() = chosen >= 0
}

// Final answer over the included frames: median age ( with the 25–75 % spread ), mean probabilities.
class SeriesSummary(
    val used: Int ,
    val total: Int ,
    val age: Float? ,
    val ageLow: Float? ,
    val ageHigh: Float? ,
    val femaleProb: Float? ,
    val race: FloatArray? ,
    val faceProb: Float? ,
    val meanMs: Long
)

fun summarize( frames: List<Frame> ) : SeriesSummary {
    val used = frames.filter { it.included }
    val ages = used.mapNotNull { it.pred.age }.sorted()
    fun quantile( q: Float ) = if ( ages.isEmpty() ) null else ages[ ( q * ( ages.size - 1 ) ).toInt() ]
    val races = used.mapNotNull { it.pred.race }
    val race = if ( races.isEmpty() ) null else FloatArray( races[ 0 ].size ) { i -> races.map { it[ i ] }.average().toFloat() }
    return SeriesSummary(
        used = used.size ,
        total = frames.size ,
        age = quantile( 0.5f ) ,
        ageLow = quantile( 0.25f ) ,
        ageHigh = quantile( 0.75f ) ,
        femaleProb = used.mapNotNull { it.pred.femaleProb }.takeIf { it.isNotEmpty() }?.average()?.toFloat() ,
        race = race ,
        faceProb = used.mapNotNull { it.pred.faceProb }.takeIf { it.isNotEmpty() }?.average()?.toFloat() ,
        meanMs = if ( frames.isEmpty() ) 0 else frames.map { it.ms }.average().toLong()
    )
}
