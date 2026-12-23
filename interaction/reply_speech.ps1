$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$speech = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$pcm = [System.IO.MemoryStream]::new()
try {
    $voices = @($speech.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'zh'
    })
    $selected = $voices | Where-Object { $_.VoiceInfo.Name -eq $request.voice } | Select-Object -First 1
    if (!$selected) {
        $selected = $voices | Where-Object { $_.VoiceInfo.Culture.Name -eq 'zh-CN' } | Select-Object -First 1
    }
    if (!$selected) {
        $selected = $voices | Select-Object -First 1
    }
    if (!$selected) {
        throw 'No enabled Chinese system voice'
    }
    $speech.SelectVoice($selected.VoiceInfo.Name)
    $speech.Rate = [int]$request.rate
    $speech.Volume = [int]$request.volume
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono
    )
    $speech.SetOutputToAudioStream($pcm, $format)
    $language = $selected.VoiceInfo.Culture.Name
    $ssml = '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{0}">{1}</speak>' -f $language, $request.body
    $speech.SpeakSsml($ssml)
    $speech.SetOutputToNull()
    $pcm.Position = 0
    $pcm.CopyTo([Console]::OpenStandardOutput())
}
finally {
    $speech.Dispose()
    $pcm.Dispose()
}
