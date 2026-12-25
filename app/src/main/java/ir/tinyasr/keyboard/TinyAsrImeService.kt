package ir.tinyasr.keyboard

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.inputmethodservice.InputMethodService
import android.os.Handler
import android.os.Looper
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.ImageButton
import android.widget.TextView
import androidx.core.content.ContextCompat
import org.json.JSONArray
import java.io.File
import java.util.concurrent.Executors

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

    // Auto language detection buffer (when EN+FA + tinylid.bin are active)
    private var awaitingLid = false
    private val lidBuffer = ArrayList<Float>()
    private val lidSampleTarget = 24000 // ~1.5 s at 16 kHz

    // Recording & UI state
    @Volatile
    private var isRecording = false
    private var currentMode: VoiceMode = VoiceMode.FA
    private var activeLangCode: String = "fa"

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

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        currentMode = modelManager.getActiveMode()
        activeLangCode = if (currentMode == VoiceMode.FA) "fa" else modelManager.getBilingualLang()
        // Pick up any glossary edits or toggles saved in SettingsActivity.
        glossaryStore.invalidateCache()
        refreshUiState()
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

        statusText?.text = getString(R.string.status_loading)
        isRecording = true
        btnMic?.isActivated = true
        waveformView?.setActive(true)

        asrExecutor.execute {
            val modelOk = ensureModelLoaded(asrFile, vadFile)
            if (!modelOk) {
                val err = TinyAsrNative.nativeGetLastError()
                mainHandler.post {
                    isRecording = false
                    refreshUiState()
                    statusText?.text = getString(R.string.status_load_error, err.ifBlank { "unknown" })
                }
                return@execute
            }

            if (useAutoLid) {
                ensureLidLoaded(modelManager.getFile(ModelKind.LID), vadFile)
                awaitingLid = lidHandle != 0L
                lidBuffer.clear()
            } else {
                awaitingLid = false
            }

            if (!awaitingLid) {
                if (!startSessionInternal(fallbackLang)) {
                    val err = TinyAsrNative.nativeGetLastError()
                    mainHandler.post {
                        isRecording = false
                        refreshUiState()
                        statusText?.text = getString(R.string.status_session_error, err.ifBlank { "unknown" })
                    }
                    return@execute
                }
            }

            mainHandler.post {
                if (!isRecording) return@post
                statusText?.text = if (awaitingLid) {
                    getString(R.string.status_detecting_lang)
                } else {
                    getString(R.string.status_listening)
                }
            }

            val started = audioRecorder.start(
                onChunk = { samples, count, rms ->
                    mainHandler.post { waveformView?.pushLevel(rms) }
                    if (isRecording) {
                        asrExecutor.execute { processAudioChunk(samples, count, fallbackLang) }
                    }
                },
                onError = { msg ->
                    mainHandler.post {
                        stopRecording()
                        statusText?.text = msg
                    }
                }
            )

            if (!started) {
                mainHandler.post {
                    isRecording = false
                    refreshUiState()
                }
            }
        }
    }

    private fun stopRecording() {
        if (!isRecording) return
        isRecording = false
        audioRecorder.stop()
        btnMic?.isActivated = false
        waveformView?.setActive(false)
        statusText?.text = getString(R.string.status_finalizing)

        val fallbackLang = if (currentMode == VoiceMode.FA) "fa" else modelManager.getBilingualLang()

        asrExecutor.execute {
            if (awaitingLid && lidBuffer.isNotEmpty()) {
                val buffered = lidBuffer.toFloatArray()
                lidBuffer.clear()
                awaitingLid = false
                val detected = if (lidHandle != 0L) {
                    TinyAsrNative.nativeDetectLanguage(lidHandle, buffered, buffered.size, "en,fa")
                        .ifBlank { fallbackLang }
                } else {
                    fallbackLang
                }
                if (startSessionInternal(detected)) {
                    val pushJson = TinyAsrNative.nativeSessionPush(sessionHandle, buffered, buffered.size)
                    handleEventsJson(pushJson)
                }
            }

            if (sessionHandle != 0L) {
                val finalJson = TinyAsrNative.nativeSessionFinish(sessionHandle)
                handleEventsJson(finalJson)
                freeSessionInternal()
            }

            mainHandler.post {
                currentInputConnection?.finishComposingText()
                refreshUiState()
            }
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

    private fun processAudioChunk(samples: FloatArray, count: Int, fallbackLang: String) {
        if (awaitingLid) {
            for (i in 0 until count) lidBuffer.add(samples[i])
            if (lidBuffer.size >= lidSampleTarget) {
                val buffered = lidBuffer.toFloatArray()
                lidBuffer.clear()
                awaitingLid = false
                val detected = TinyAsrNative.nativeDetectLanguage(lidHandle, buffered, buffered.size, "en,fa")
                    .ifBlank { fallbackLang }
                mainHandler.post {
                    statusText?.text = getString(R.string.status_listening_lang, detected.uppercase())
                }
                if (startSessionInternal(detected)) {
                    val json = TinyAsrNative.nativeSessionPush(sessionHandle, buffered, buffered.size)
                    handleEventsJson(json)
                }
            }
            return
        }

        if (sessionHandle == 0L) return
        val json = TinyAsrNative.nativeSessionPush(sessionHandle, samples, count)
        handleEventsJson(json)
    }

    private fun applyGlossaryIfActive(text: String): String {
        if (text.isEmpty()) return text
        return if (glossaryStore.isEnabled()) {
            glossaryStore.apply(text)
        } else {
            text
        }
    }

    private fun handleEventsJson(rawJson: String) {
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
                            mainHandler.post {
                                currentInputConnection?.commitText("$processed ", 1)
                            }
                        }
                    }
                    "partial" -> {
                        val open = extractWordsText(ev.optJSONArray("open"))
                        val tail = extractWordsText(ev.optJSONArray("tail"))
                        val combined = listOf(open, tail).filter { it.isNotEmpty() }.joinToString(" ")
                        if (combined.isNotEmpty()) {
                            val processed = applyGlossaryIfActive(combined)
                            mainHandler.post {
                                currentInputConnection?.setComposingText(processed, 1)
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
            switchToPreviousInputMethod()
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
}
