package ir.tinyasr.keyboard

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputMethodManager
import android.widget.ImageButton
import android.widget.TextView
import androidx.core.content.ContextCompat
import org.json.JSONArray
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException

/**
 * Offline Persian & English voice-typing InputMethodService powered by TelegramMessenger/TinyASR.
 *
 * Defaults to Persian (fa) dictation with the offline Persian -> English GlossaryEngine enabled
 * so spoken medical and tech/AI terms are converted cleanly inline before commitText(...).
 */
class TinyAsrImeService : InputMethodService() {

    private lateinit var modelManager: ModelManager
    private lateinit var glossaryStore: GlossaryStore
    private val audioRecorder = AudioRecorder()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val asrExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "TinyAsr-Inference").apply {
            priority = Thread.MAX_PRIORITY
        }
    }

    // Native handles (accessed ONLY on asrExecutor)
    private var modelHandle: Long = 0L
    private var loadedModelPath: String? = null
    private var lidHandle: Long = 0L
    private var loadedLidPath: String? = null
    private var sessionHandle: Long = 0L

    // Auto language detection buffer (EN+FA + tinylid.bin), accessed ONLY on asrExecutor
    private var awaitingLid = false
    private val lidBuffer = FloatArray(LID_BUFFER_CAPACITY)
    private var lidCount = 0
    private var lidNextCheck = 0

    /** One tap-to-stop recording. Results are delivered only to the editor it was started in. */
    private class Dictation(val editorGeneration: Int, val fallbackLang: String)

    // Recording & UI state (main thread)
    private var activeDictation: Dictation? = null
    private val isRecording: Boolean get() = activeDictation != null
    private var editorGeneration = 0
    private var hasComposingText = false
    private var currentMode: VoiceMode = VoiceMode.FA
    private var activeLangCode: String = "fa"

    // The dictation that owns the open native session (asrExecutor)
    private var engineDictation: Dictation? = null

    // Views
    private var rootView: View? = null
    private var btnMic: ImageButton? = null
    private var btnModeFa: TextView? = null
    private var btnModeEnFa: TextView? = null
    private var btnSubLang: TextView? = null
    private var statusText: TextView? = null
    private var waveformView: WaveformView? = null
    private val punctButtons = mutableListOf<TextView>()

    override fun onCreate() {
        super.onCreate()
        modelManager = ModelManager(this)
        glossaryStore = GlossaryStore(this)
        currentMode = modelManager.getActiveMode()
        activeLangCode = modelManager.getBilingualLang()
    }

    override fun onCreateInputView(): View {
        val view = layoutInflater.inflate(R.layout.keyboard_view, null)
        rootView = view

        btnMic = view.findViewById(R.id.btn_mic)
        btnModeFa = view.findViewById(R.id.btn_mode_fa)
        btnModeEnFa = view.findViewById(R.id.btn_mode_en_fa)
        btnSubLang = view.findViewById(R.id.btn_sub_lang)
        statusText = view.findViewById(R.id.txt_status)
        waveformView = view.findViewById(R.id.waveform_view)

        punctButtons.clear()
        val punctIds = listOf(
            R.id.btn_punct_1,
            R.id.btn_punct_2,
            R.id.btn_punct_3,
            R.id.btn_punct_4,
            R.id.btn_punct_5
        )
        for (id in punctIds) {
            val tv = view.findViewById<TextView>(id)
            punctButtons.add(tv)
            tv.setOnClickListener {
                hasComposingText = false
                currentInputConnection?.commitText(tv.text.toString(), 1)
            }
        }

        btnMic?.setOnClickListener { toggleRecording() }

        btnModeFa?.setOnClickListener { switchMode(VoiceMode.FA) }
        btnModeEnFa?.setOnClickListener { switchMode(VoiceMode.EN_FA) }
        btnSubLang?.setOnClickListener { toggleBilingualSubLang() }

        view.findViewById<ImageButton>(R.id.btn_globe).setOnClickListener {
            switchToPreviousKeyboard()
        }
        view.findViewById<ImageButton>(R.id.btn_settings).setOnClickListener {
            openSettings()
        }
        view.findViewById<View>(R.id.btn_space).setOnClickListener {
            hasComposingText = false
            currentInputConnection?.commitText(" ", 1)
        }
        view.findViewById<ImageButton>(R.id.btn_backspace).setOnClickListener {
            handleBackspace()
        }
        view.findViewById<ImageButton>(R.id.btn_enter).setOnClickListener {
            handleEnter()
        }

        refreshUiState()
        return view
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        if (restarting) hasComposingText = false else onEditorChanged()
    }

    override fun onFinishInput() {
        onEditorChanged()
        super.onFinishInput()
    }

    private fun onEditorChanged() {
        if (isRecording) stopRecording()
        editorGeneration++
        hasComposingText = false
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        currentMode = modelManager.getActiveMode()
        activeLangCode = if (currentMode == VoiceMode.FA) "fa" else modelManager.getBilingualLang()
        // Pick up any glossary edits or toggles saved in SettingsActivity.
        glossaryStore.invalidateCache()
        refreshUiState()
        syncModelsInBackground()
    }

    private fun syncModelsInBackground() {
        asrExecutor.execute {
            if (modelManager.syncFromExternalDropDir() > 0) {
                mainHandler.post { refreshUiState() }
            }
        }
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        if (isRecording) {
            stopRecording()
        }
        super.onFinishInputView(finishingInput)
    }

    override fun onDestroy() {
        stopRecording()
        asrExecutor.execute {
            freeSessionInternal()
            freeModelInternal()
            freeLidInternal()
        }
        asrExecutor.shutdown()
        super.onDestroy()
    }

    private fun switchMode(mode: VoiceMode) {
        if (currentMode == mode) return
        if (isRecording) stopRecording()
        currentMode = mode
        modelManager.setActiveMode(mode)
        activeLangCode = if (mode == VoiceMode.FA) "fa" else modelManager.getBilingualLang()
        refreshUiState()
        preloadModelAsync()
    }

    private fun toggleBilingualSubLang() {
        if (currentMode != VoiceMode.EN_FA) return
        if (isRecording) stopRecording()
        val next = if (activeLangCode == "en") "fa" else "en"
        activeLangCode = next
        modelManager.setBilingualLang(next)
        refreshUiState()
    }

    private fun refreshUiState() {
        val status = modelManager.getStatus()
        val faSelected = currentMode == VoiceMode.FA
        btnModeFa?.isSelected = faSelected
        btnModeEnFa?.isSelected = !faSelected

        if (currentMode == VoiceMode.EN_FA) {
            btnSubLang?.visibility = View.VISIBLE
            btnSubLang?.text = when {
                status.lidReady -> getString(R.string.lang_auto_chip)
                activeLangCode == "en" -> "EN"
                else -> "FA"
            }
        } else {
            btnSubLang?.visibility = View.GONE
        }

        val puncts = if (currentMode == VoiceMode.EN_FA && activeLangCode == "en") {
            listOf(".", ",", "?", "!", ":")
        } else {
            listOf(".", "،", "؟", "؛", ":")
        }
        punctButtons.forEachIndexed { idx, tv ->
            tv.text = puncts.getOrElse(idx) { "." }
        }

        btnMic?.isActivated = isRecording
        waveformView?.setActive(isRecording)

        if (!isRecording) {
            val missingVad = !status.vadReady
            val resolved = modelManager.resolveAsrModel(currentMode)
            statusText?.text = when {
                !hasAudioPermission() -> getString(R.string.status_need_mic_permission)
                missingVad -> getString(R.string.status_missing_vad)
                resolved == null -> getString(R.string.status_missing_model)
                else -> getString(R.string.status_ready)
            }
        }
    }

    private fun toggleRecording() {
        if (isRecording) {
            stopRecording()
        } else {
            startRecording()
        }
    }

    private fun startRecording() {
        if (!hasAudioPermission()) {
            statusText?.text = getString(R.string.status_need_mic_permission)
            openSettings()
            return
        }

        val vadFile = modelManager.getFile(ModelKind.VAD)
        if (!vadFile.exists() || vadFile.length() < 1024L) {
            statusText?.text = getString(R.string.status_missing_vad)
            openSettings()
            return
        }

        val resolved = modelManager.resolveAsrModel(currentMode)
        if (resolved == null) {
            statusText?.text = getString(R.string.status_missing_model)
            openSettings()
            return
        }

        val (asrFile, fallbackLang) = resolved
        val useAutoLid = (currentMode == VoiceMode.EN_FA) && modelManager.isReady(ModelKind.LID)
        val dictation = Dictation(editorGeneration, fallbackLang)
        activeDictation = dictation

        statusText?.text = getString(R.string.status_loading)
        btnMic?.isActivated = true
        waveformView?.setActive(true)

        // Queued before any audio: the single-threaded executor runs it first, and the chunks
        // captured while the model loads wait behind it.
        asrExecutor.execute { openEngine(dictation, asrFile, vadFile, useAutoLid) }

        // Started here on the main thread, so stopRecording() can never run before the mic starts.
        var startError: String? = null
        val started = audioRecorder.start(
            onChunk = { samples, count, rms ->
                mainHandler.post {
                    if (activeDictation === dictation) waveformView?.pushLevel(rms)
                }
                try {
                    asrExecutor.execute { processAudioChunk(dictation, samples, count) }
                } catch (_: RejectedExecutionException) {
                    // The service is being destroyed.
                }
            },
            onError = { msg ->
                startError = msg
                mainHandler.post {
                    if (activeDictation === dictation) {
                        stopRecording()
                        statusText?.text = msg
                    }
                }
            }
        )

        if (!started) {
            abortRecording(dictation, startError)
            asrExecutor.execute { finishEngine(dictation) }
        }
    }

    /** Main thread: give up on [dictation] and keep [message] on screen. */
    private fun abortRecording(dictation: Dictation, message: String?) {
        if (activeDictation !== dictation) return
        activeDictation = null
        audioRecorder.stop()
        refreshUiState()
        if (message != null) statusText?.text = message
    }

    /** asrExecutor: load the models and, unless the language is still unknown, open the session. */
    private fun openEngine(dictation: Dictation, asrFile: File, vadFile: File, useAutoLid: Boolean) {
        engineDictation = null
        if (!ensureModelLoaded(asrFile, vadFile)) {
            val err = TinyAsrNative.nativeGetLastError().ifBlank { "unknown" }
            mainHandler.post {
                abortRecording(dictation, getString(R.string.status_load_error, err))
            }
            return
        }

        if (useAutoLid) ensureLidLoaded(modelManager.getFile(ModelKind.LID), vadFile)
        awaitingLid = useAutoLid && lidHandle != 0L
        lidCount = 0
        lidNextCheck = LID_MIN_SPEECH

        if (!awaitingLid && !startSessionInternal(dictation.fallbackLang)) {
            val err = TinyAsrNative.nativeGetLastError().ifBlank { "unknown" }
            mainHandler.post {
                abortRecording(dictation, getString(R.string.status_session_error, err))
            }
            return
        }

        engineDictation = dictation
        val detecting = awaitingLid
        mainHandler.post {
            if (activeDictation !== dictation) return@post
            statusText?.text = getString(
                if (detecting) R.string.status_detecting_lang else R.string.status_listening
            )
        }
    }

    private fun stopRecording() {
        val dictation = activeDictation ?: return
        activeDictation = null
        // Joins the recorder thread, so its last chunk is queued before the finalize task below.
        audioRecorder.stop()
        btnMic?.isActivated = false
        waveformView?.setActive(false)
        statusText?.text = getString(R.string.status_finalizing)

        asrExecutor.execute { finishEngine(dictation) }
    }

    /** asrExecutor: flush buffered audio, emit the final words and close the session. */
    private fun finishEngine(dictation: Dictation) {
        if (engineDictation !== dictation) return // never opened: the error is already on screen

        if (awaitingLid && lidCount > 0) startSessionFromLidBuffer(dictation)
        awaitingLid = false

        if (sessionHandle != 0L) {
            handleEventsJson(dictation, TinyAsrNative.nativeSessionFinish(sessionHandle))
            freeSessionInternal()
        }
        engineDictation = null

        mainHandler.post {
            if (dictation.editorGeneration == editorGeneration) {
                currentInputConnection?.finishComposingText()
                hasComposingText = false
            }
            refreshUiState()
        }
    }

    private fun preloadModelAsync() {
        val vadFile = modelManager.getFile(ModelKind.VAD)
        val resolved = modelManager.resolveAsrModel(currentMode) ?: return
        if (!vadFile.exists()) return
        asrExecutor.execute {
            ensureModelLoaded(resolved.first, vadFile)
        }
    }

    private fun processAudioChunk(dictation: Dictation, samples: FloatArray, count: Int) {
        if (engineDictation !== dictation) return

        if (awaitingLid) {
            val n = minOf(count, lidBuffer.size - lidCount)
            samples.copyInto(lidBuffer, lidCount, 0, n)
            lidCount += n
            if (lidCount >= lidNextCheck) checkLanguage(dictation)
            return
        }

        if (sessionHandle == 0L) return
        handleEventsJson(dictation, TinyAsrNative.nativeSessionPush(sessionHandle, samples, count))
    }

    /** Decide the language only once enough SPEECH (not just audio) has been heard. */
    private fun checkLanguage(dictation: Dictation) {
        val measured = TinyAsrNative.nativeSpeechSamples(lidHandle, lidBuffer, lidCount)
        val speech = if (measured >= 0) measured else lidCount // no VAD: go by duration

        if (speech >= LID_MIN_SPEECH || (speech > 0 && lidCount >= LID_MAX_WAIT)) {
            startSessionFromLidBuffer(dictation)
            return
        }
        if (speech == 0 && lidCount > 2 * LID_KEEP_SILENCE) {
            // Only silence so far: keep the last second (it may hold the first syllable).
            lidBuffer.copyInto(lidBuffer, 0, lidCount - LID_KEEP_SILENCE, lidCount)
            lidCount = LID_KEEP_SILENCE
        }
        lidNextCheck = lidCount + LID_CHECK_STEP
    }

    private fun startSessionFromLidBuffer(dictation: Dictation) {
        val buffered = lidBuffer.copyOf(lidCount)
        lidCount = 0
        awaitingLid = false
        val detected = TinyAsrNative.nativeDetectLanguage(lidHandle, buffered, buffered.size, "en,fa")
            .ifBlank { dictation.fallbackLang }
        mainHandler.post {
            if (activeDictation === dictation) {
                statusText?.text = getString(R.string.status_listening_lang, detected.uppercase())
            }
        }
        if (startSessionInternal(detected)) {
            handleEventsJson(
                dictation,
                TinyAsrNative.nativeSessionPush(sessionHandle, buffered, buffered.size)
            )
        }
    }

    private fun applyGlossaryIfActive(text: String): String {
        if (text.isEmpty()) return text
        return if (glossaryStore.isEnabled()) {
            glossaryStore.apply(text)
        } else {
            text
        }
    }

    /** Main thread delivery, dropped if the user has moved to another editor. */
    private fun deliver(dictation: Dictation, action: (InputConnection) -> Unit) {
        mainHandler.post {
            if (dictation.editorGeneration != editorGeneration) return@post
            currentInputConnection?.let(action)
        }
    }

    private fun handleEventsJson(dictation: Dictation, rawJson: String) {
        if (rawJson.isBlank() || rawJson == "[]") return
        try {
            val events = JSONArray(rawJson)
            for (i in 0 until events.length()) {
                val ev = events.optJSONObject(i) ?: continue
                when (ev.optString("type")) {
                    "commit", "replace" -> {
                        val words = extractWordsText(ev.optJSONArray("words"))
                        if (words.isNotEmpty()) {
                            val processed = applyGlossaryIfActive(words)
                            deliver(dictation) { ic ->
                                ic.commitText("$processed ", 1)
                                hasComposingText = false
                            }
                        }
                    }
                    "partial" -> {
                        val open = extractWordsText(ev.optJSONArray("open"))
                        val tail = extractWordsText(ev.optJSONArray("tail"))
                        val combined = listOf(open, tail).filter { it.isNotEmpty() }.joinToString(" ")
                        val processed = applyGlossaryIfActive(combined)
                        deliver(dictation) { ic ->
                            // An empty partial withdraws what is shown. Without a composing region
                            // setComposingText("") would delete the user's selection, hence the flag.
                            if (processed.isNotEmpty() || hasComposingText) {
                                ic.setComposingText(processed, 1)
                                hasComposingText = processed.isNotEmpty()
                            }
                        }
                    }
                }
            }
        } catch (_: Exception) {
        }
    }

    private fun extractWordsText(words: JSONArray?): String {
        if (words == null || words.length() == 0) return ""
        val sb = StringBuilder()
        for (i in 0 until words.length()) {
            val w = words.optJSONObject(i) ?: continue
            val t = w.optString("text", "")
            if (t.isEmpty()) continue
            val join = w.optBoolean("join", false)
            if (sb.isNotEmpty() && !join && !t.startsWith(" ")) {
                sb.append(' ')
            }
            sb.append(t)
        }
        return sb.toString().trim()
    }

    private fun ensureModelLoaded(asrFile: File, vadFile: File): Boolean {
        if (modelHandle != 0L && loadedModelPath == asrFile.absolutePath) {
            return true
        }
        freeSessionInternal()
        freeModelInternal()
        TinyAsrNative.nativePinToBigCores()
        val handle = TinyAsrNative.nativeLoadModel(asrFile.absolutePath, vadFile.absolutePath, 0)
        if (handle == 0L) return false
        modelHandle = handle
        loadedModelPath = asrFile.absolutePath
        return true
    }

    private fun ensureLidLoaded(lidFile: File, vadFile: File) {
        if (lidHandle != 0L && loadedLidPath == lidFile.absolutePath) return
        freeLidInternal()
        if (!lidFile.exists()) return
        val handle = TinyAsrNative.nativeLoadLid(lidFile.absolutePath, vadFile.absolutePath)
        if (handle != 0L) {
            lidHandle = handle
            loadedLidPath = lidFile.absolutePath
        }
    }

    private fun startSessionInternal(lang: String): Boolean {
        freeSessionInternal()
        if (modelHandle == 0L) return false
        val handle = TinyAsrNative.nativeSessionNew(modelHandle, lang, 4, false)
        if (handle == 0L) return false
        sessionHandle = handle
        return true
    }

    private fun freeSessionInternal() {
        if (sessionHandle != 0L) {
            TinyAsrNative.nativeSessionFree(sessionHandle)
            sessionHandle = 0L
        }
    }

    private fun freeModelInternal() {
        if (modelHandle != 0L) {
            TinyAsrNative.nativeFreeModel(modelHandle)
            modelHandle = 0L
            loadedModelPath = null
        }
    }

    private fun freeLidInternal() {
        if (lidHandle != 0L) {
            TinyAsrNative.nativeFreeLid(lidHandle)
            lidHandle = 0L
            loadedLidPath = null
        }
    }

    private fun handleBackspace() {
        val ic = currentInputConnection ?: return
        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            ic.commitText("", 1)
        } else {
            ic.deleteSurroundingText(1, 0)
        }
    }

    private fun handleEnter() {
        val ic = currentInputConnection ?: return
        val info = currentInputEditorInfo
        val action = (info?.imeOptions ?: 0) and EditorInfo.IME_MASK_ACTION
        val isMultiLine = ((info?.inputType ?: 0) and EditorInfo.TYPE_TEXT_FLAG_MULTI_LINE) != 0
        if (!isMultiLine && action != EditorInfo.IME_ACTION_NONE && action != EditorInfo.IME_ACTION_UNSPECIFIED) {
            ic.performEditorAction(action)
        } else {
            ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ENTER))
            ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ENTER))
        }
    }

    private fun switchToPreviousKeyboard() {
        val switched = try {
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.P && switchToPreviousInputMethod()
        } catch (_: Exception) {
            false
        }
        if (!switched) {
            val imm = getSystemService(INPUT_METHOD_SERVICE) as? InputMethodManager
            imm?.showInputMethodPicker()
        }
    }

    private fun openSettings() {
        val intent = Intent(this, SettingsActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        startActivity(intent)
    }

    private fun hasAudioPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    private companion object {
        const val LID_MIN_SPEECH = 24_000 // 1.5 s of speech at 16 kHz
        const val LID_MAX_WAIT = 64_000 // decide on less speech after 4 s of audio
        const val LID_CHECK_STEP = 8_000
        const val LID_KEEP_SILENCE = 16_000
        const val LID_BUFFER_CAPACITY = 160_000
    }
}
