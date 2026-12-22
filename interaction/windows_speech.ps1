param(
    [Parameter(Mandatory=$true)][ValidateSet('recognize','dictation','synthesize')][string]$Mode,
    [Parameter(Mandatory=$true)][string]$Wave,
    [string]$InputText,
    [ValidateSet('default','warm','brief')][string]$Style = 'default'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$culture = [Globalization.CultureInfo]::GetCultureInfo('zh-CN')

if ($Mode -ne 'synthesize') {
    $info = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
        Where-Object { $_.Culture.Name -eq $culture.Name } | Select-Object -First 1
    if ($null -eq $info) { throw 'Chinese desktop recognizer unavailable.' }
    $engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new($info)
    try {
        if ($Mode -eq 'dictation') {
            $engine.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new())
        } else {
            $choices = [System.Speech.Recognition.Choices]::new()
            $phrases = [IO.File]::ReadAllLines($InputText, [Text.Encoding]::UTF8)
            $choices.Add([string[]]$phrases)
            $builder = [System.Speech.Recognition.GrammarBuilder]::new()
            $builder.Culture = $culture
            $builder.Append($choices)
            $engine.LoadGrammar([System.Speech.Recognition.Grammar]::new($builder))
        }
        $engine.SetInputToWaveFile($Wave)
        $result = $engine.Recognize([TimeSpan]::FromSeconds(8))
        if ($null -ne $result) {
            @{ text = $result.Text; confidence = $result.Confidence } | ConvertTo-Json -Compress
        } else {
            '{"text":"","confidence":0}'
        }
    } finally {
        $engine.Dispose()
    }
} else {
    $voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    try {
        $info = $voice.GetInstalledVoices() | Where-Object {
            $_.Enabled -and $_.VoiceInfo.Culture.Name -eq $culture.Name
        } | Select-Object -First 1
        if ($null -eq $info) { throw 'Chinese desktop voice unavailable.' }
        $voice.SelectVoice($info.VoiceInfo.Name)
        $voice.Rate = @{default=0; warm=-1; brief=2}[$Style]
        $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
            16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
            [System.Speech.AudioFormat.AudioChannel]::Mono)
        $voice.SetOutputToWaveFile($Wave, $format)
        $voice.Speak([IO.File]::ReadAllText($InputText, [Text.Encoding]::UTF8))
    } finally {
        $voice.Dispose()
    }
}
